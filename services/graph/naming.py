"""Name clusters at once from their papers' words, and optionally better with a language model."""

import asyncio
import html
import json
import logging
import re
from collections import Counter, OrderedDict
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from hashlib import sha256
from heapq import heapify, heappop
from math import inf, log
from time import monotonic
from typing import Annotated, Literal, Protocol, Self

from pydantic import BaseModel, ConfigDict, StringConstraints, model_validator

from openknowledge_contracts.api import CorpusId
from openknowledge_contracts.graph import MAX_LABEL, LabelSource
from services.http import run_blocking

logger = logging.getLogger("openknowledge.graph")

EvidenceTier = Literal["public_metadata", "restricted_internal"]
_FAILURE_TTL = 60.0

_STOPWORDS = frozenset(
    """a about above after again against all also although am among an and any are as at be because
    been before being below between beyond both but by can could did do does doing down during each
    either et al few for from further had has have having he her here hers him his how however i if
    in into is it its itself just may me might more most must my neither no nor not of off on once
    one only onto or other our out over own per rather same she should since so some such than that
    the their them then there therefore these they this those three through thus to too towards
    toward two under until up upon us very via versus vs was we were what when where whether which
    while who whom whose why will with within without would yet you your""".split()
)
# Academic boilerplate in singular form, dropped like a stopword.
_BOILERPLATE = frozenset(
    """abstract aim approach article author based conclusion demonstrate different discuss examine
    existing experiment experimental explore finding improve improved improving include including
    introduce introduction investigate investigating investigation method methodology new novel
    objective overview paper present presented presenting problem propose proposed proposing provide
    provided recent research result show shown significant significantly study studied studying
    state-of-the-art use used useful using various work""".split()
)
# Too general to name a cluster alone, but good in a pair such as "peer review".
_ONLY_IN_PAIRS = frozenset(
    """algorithm analysis application case challenge data dataset design development effect
    evaluation framework high large large-scale low model performance process review survey system
    task technique technology theory""".split()
)
_MARKUP = re.compile(r"</?[a-zA-Z][^<>]{0,80}>")
_WORD = re.compile(r"[^\W_]+(?:['’-][^\W_]+)*")
_MAX_WORD = 40
TOP_K = 6

type _Term = tuple[str, ...]
# Neighbouring content words as (key, surface).
type _Run = list[tuple[str, str]]


def _fold(word: str) -> str:
    """Give the singular and plural of a regular noun one key. Keys are never shown."""
    word = word.removesuffix("'s")
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 4 and word.endswith(("sses", "ches", "shes", "xes")):
        return word[:-2]
    if len(word) > 3 and word.endswith("s") and not word.endswith(("ss", "us", "is")):
        return word[:-1]
    return word


def _content(match: str) -> tuple[str, str, bool] | None:
    """Return a word's key, its surface and whether it ends a phrase, or None to drop it."""
    word, _, suffix = match.rpartition("-")
    # Read "BERT-based" as BERT, and let no phrase go on after it.
    cut = bool(word) and suffix.lower() == "based"
    if not cut:
        word = match
    lower = word.lower().replace("’", "'")
    key = _fold(lower)
    if (
        lower in _STOPWORDS
        or lower == "let's"
        or (lower != "van't" and lower.endswith(("n't", "'m", "'re", "'ve", "'ll", "'d")))
        # Such as "it's".
        or key in _STOPWORDS
        or key in _BOILERPLATE
        or not 2 <= len(word) <= _MAX_WORD
        or not any(map(str.isalpha, word))
    ):
        return None
    # Keep BERT, mRNA and COVID-19, but lower the capitals of title case.
    special = any(any(map(str.isupper, part[1:])) for part in word.split("-"))
    return key, word if special else word.lower(), cut


class _Reader:
    """Reads each text once, and counts each cluster once that a finer layer leaves whole."""

    def __init__(self) -> None:
        self._words: dict[str, tuple[str, str, bool] | None] = {}
        self._texts: dict[str, list[_Run]] = {}
        self._clusters: dict[tuple[str, ...], _Terms] = {}

    def terms(self, texts: Sequence[str]) -> "_Terms":
        key = tuple(texts)
        if key not in self._clusters:
            self._clusters[key] = _Terms(run for text in key for run in self.runs(text))
        return self._clusters[key]

    def runs(self, text: str) -> list[_Run]:
        if text not in self._texts:
            self._texts[text] = list(self._read(text))
        return self._texts[text]

    def _read(self, text: str) -> Iterator[_Run]:
        """Yield neighbouring content words. Punctuation, markup and dropped words end a run."""
        text = _MARKUP.sub("|", html.unescape(text))
        if text.isupper():
            text = text.lower()
        run: _Run = []
        end = 0
        for match in _WORD.finditer(text):
            if run and text[end : match.start()].strip():
                yield run
                run = []
            end = match.end()
            word = match.group()
            if word not in self._words:
                self._words[word] = _content(word)
            content = self._words[word]
            if content is not None:
                run.append(content[:2])
            if run and (content is None or content[2]):
                yield run
                run = []
        if run:
            yield run


class _Terms:
    """The counts of one cluster."""

    def __init__(self, runs: Iterable[_Run]) -> None:
        self.words = 0
        self.counts: Counter[_Term] = Counter()
        # Used only to join two overlapping pairs.
        self.triples: Counter[_Term] = Counter()
        self._surfaces: dict[str, Counter[str]] = {}
        for run in runs:
            keys = [key for key, _ in run]
            self.words += len(keys)
            self.counts.update((key,) for key in keys if key not in _ONLY_IN_PAIRS)
            self.counts.update(p for p in zip(keys, keys[1:], strict=False) if p[0] != p[1])
            self.triples.update(zip(keys, keys[1:], keys[2:], strict=False))
            for key, surface in run:
                self._surfaces.setdefault(key, Counter())[surface] += 1

    def show(self, term: _Term) -> str:
        """Write each word in its most common form."""
        return " ".join(
            min(self._surfaces[key].items(), key=lambda item: (-item[1], item[0]))[0]
            for key in term
        )

    def _join(self, left: _Term, right: _Term) -> _Term | None:
        """Join "graph neural" and "neural network" if they mostly occur as one phrase."""
        if len(left) != 2 or len(right) != 2:
            return None
        for a, b in ((left, right), (right, left)):
            joined = (*a, b[1])
            if a[1] == b[0] and self.triples[joined] * 2 > max(self.counts[a], self.counts[b]):
                return joined
        return None

    def merge(self, chosen: _Term, term: _Term) -> _Term | None:
        """Return one phrase in place of two, if the second mostly repeats the first."""
        if set(term) <= set(chosen):
            return chosen
        # "Language" adds little to "language models" if that is how it is mostly used.
        if set(chosen) <= set(term) and self.counts[term] * 2 > self.counts[chosen]:
            return term
        return self._join(chosen, term)


def _select(terms: _Terms, scores: Mapping[_Term, float], top_k: int) -> tuple[str, ...]:
    # On equal scores a pair precedes its words, and the alphabet decides the rest.
    ranked = [(-score, -len(term), term) for term, score in scores.items()]
    heapify(ranked)  # Few of the terms are needed, so do not sort them all.
    chosen: list[_Term] = []
    while ranked:
        term = heappop(ranked)[2]
        for i, other in enumerate(chosen):
            if merged := terms.merge(other, term):
                # The longer phrase can also cover words chosen after this one.
                covered = [t for t in chosen[i + 1 :] if set(t) <= set(merged)]
                chosen[i] = merged
                chosen = [t for t in chosen if t not in covered]
                break
        else:
            if len(chosen) == top_k:
                break
            chosen.append(term)
    return tuple(terms.show(term) for term in chosen)


def extract_ctfidf_keyphrases(
    documents: Mapping[int, Sequence[str]], *, top_k: int = TOP_K
) -> dict[int, tuple[str, ...]]:
    """Find what sets each cluster's texts apart from the other clusters' texts.

    Scores words and pairs by class-based TF-IDF (Grootendorst 2022), tf * log(1 + A / f), where
    tf counts a term in the cluster, f in all clusters, and A is the mean number of content words
    per cluster. Two overlapping pairs become one phrase of three words if they occur as one.
    The order of clusters and texts does not matter. A cluster without usable words gets no phrase.
    """
    if top_k < 1:
        raise ValueError("top_k must be positive")
    return _extract(documents, top_k, _Reader())


def _extract(
    documents: Mapping[int, Sequence[str]], top_k: int, reader: _Reader
) -> dict[int, tuple[str, ...]]:
    clusters = {cluster: reader.terms(texts) for cluster, texts in documents.items()}
    totals: Counter[_Term] = Counter()
    for terms in clusters.values():
        totals.update(terms.counts)
    average = sum(terms.words for terms in clusters.values()) / max(len(clusters), 1)
    return {
        cluster: _select(
            terms,
            {term: tf * log(1 + average / totals[term]) for term, tf in terms.counts.items()},
            top_k,
        )
        for cluster, terms in clusters.items()
    }


def instant_label(keyphrases: Sequence[str], *, limit: int = 3) -> str:
    """Return a readable label such as "Graph Neural Networks · Citation Intent"."""
    label = ""
    for phrase in keyphrases[:limit]:
        words = (word[:1].upper() + word[1:] if word.islower() else word for word in phrase.split())
        longer = f"{label} · {' '.join(words)}" if label else " ".join(words)
        if len(longer) > MAX_LABEL:
            break
        label = longer
    return label


class _Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True, hide_input_in_errors=True)


class ClusterLabel(_Frozen):
    # Empty if the cluster has no keyphrase.
    label: Annotated[str, StringConstraints(strip_whitespace=True, max_length=MAX_LABEL)]
    long_label: (
        Annotated[str, StringConstraints(strip_whitespace=True, max_length=MAX_LABEL)] | None
    ) = None
    label_source: LabelSource


class PaperEvidence(_Frozen):
    """Metadata for one paper used to select diverse cluster representatives."""

    id: CorpusId
    title: str
    year: int | None = None
    citation_count: int | None = None
    abstract_excerpt: str | None = None


def _norm_title(title: str) -> str:
    return " ".join(_WORD.findall(title.lower()))


def _title_tokens(title: str) -> frozenset[str]:
    tokens: set[str] = set()
    for match in _WORD.finditer(title):
        content = _content(match.group())
        if content is not None:
            tokens.add(content[0])
    return frozenset(tokens)


def _jaccard(a: frozenset[str], b: frozenset[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def select_diverse_papers(
    papers: Sequence[PaperEvidence], *, limit: int = 8
) -> tuple[PaperEvidence, ...]:
    """Pick deduplicated representatives spanning central, distinct, and recent work.

    Assumes ``papers`` is already ranked by cluster centrality/score (most central first).
    """
    if limit < 1 or not papers:
        return ()

    unique: list[PaperEvidence] = []
    seen_titles: set[str] = set()
    for paper in papers:
        title = paper.title.strip()
        if not title:
            continue
        norm = _norm_title(title)
        if norm and norm in seen_titles:
            continue
        if norm:
            seen_titles.add(norm)
        unique.append(paper)

    if len(unique) <= limit:
        return tuple(unique)

    central_quota = max(1, (limit + 2) // 3)
    recent_quota = max(1, limit // 4) if limit >= 3 else 0
    distinct_quota = max(0, limit - central_quota - recent_quota)

    chosen: list[PaperEvidence] = unique[:central_quota]
    chosen_ids: set[str] = {p.id for p in chosen}
    chosen_tokens: list[frozenset[str]] = [_title_tokens(p.title) for p in chosen]
    remaining = [(idx, p, _title_tokens(p.title)) for idx, p in enumerate(unique[central_quota:])]

    # Pick lexically distinct papers that cover angles missing from the central papers.
    for _ in range(distinct_quota):
        if not remaining:
            break
        best_pos = min(
            range(len(remaining)),
            key=lambda pos: (
                max((_jaccard(remaining[pos][2], tok) for tok in chosen_tokens), default=0.0),
                remaining[pos][0],
            ),
        )
        _, picked, picked_tok = remaining.pop(best_pos)
        chosen.append(picked)
        chosen_ids.add(picked.id)
        chosen_tokens.append(picked_tok)

    # Pick the most recent papers not already selected.
    if recent_quota and remaining:
        dated = [item for item in remaining if item[1].year is not None]
        dated.sort(key=lambda item: (-(item[1].year or 0), item[0]))
        for _, picked, _ in dated[:recent_quota]:
            if picked.id not in chosen_ids and len(chosen) < limit:
                chosen.append(picked)
                chosen_ids.add(picked.id)

    # Fill any leftover slots in original ranked order.
    if len(chosen) < limit:
        for paper in unique:
            if paper.id not in chosen_ids:
                chosen.append(paper)
                chosen_ids.add(paper.id)
                if len(chosen) == limit:
                    break

    return tuple(chosen)


def _check_tier_boundary(
    tier: EvidenceTier,
    abstract_excerpts: tuple[str, ...],
    intent_counts: tuple[tuple[str, int], ...],
    papers: tuple[PaperEvidence, ...] = (),
) -> None:
    has_restricted = (
        bool(abstract_excerpts)
        or bool(intent_counts)
        or any(paper.abstract_excerpt for paper in papers)
    )
    if tier == "public_metadata" and has_restricted:
        raise ValueError("restricted evidence requires restricted_internal tier")


class ClusterNamingInput(_Frozen):
    """What a summarizer sees of a cluster, explicitly scoped by evidence tier."""

    member_ids: tuple[CorpusId, ...]
    keyphrases: tuple[str, ...]
    parent_id: int | None = None
    # Diverse representative titles (central, distinct, recent).
    titles: tuple[str, ...]
    evidence_tier: EvidenceTier = "public_metadata"
    year_range: tuple[int, int] | None = None
    citation_spread: tuple[int, int] | None = None
    archetype_counts: tuple[tuple[str, int], ...] = ()
    parent_topic: str | None = None
    sibling_keyphrases: tuple[str, ...] = ()
    child_keyphrases: tuple[str, ...] = ()
    # Restricted / internal-only fields (never populated on public_metadata tier).
    abstract_excerpts: tuple[str, ...] = ()
    intent_counts: tuple[tuple[str, int], ...] = ()

    @model_validator(mode="after")
    def check_evidence(self) -> Self:
        _check_tier_boundary(self.evidence_tier, self.abstract_excerpts, self.intent_counts)
        if self.year_range is not None and self.year_range[0] > self.year_range[1]:
            raise ValueError("inverted year_range")
        if self.citation_spread is not None and (
            self.citation_spread[0] < 0 or self.citation_spread[0] > self.citation_spread[1]
        ):
            raise ValueError("invalid citation_spread")
        return self


class ClusterDocuments(_Frozen):
    """Cluster inputs for keyphrase extraction and optional LLM naming."""

    member_ids: tuple[CorpusId, ...]
    titles: tuple[str, ...]
    parent_id: int | None = None
    evidence_tier: EvidenceTier = "public_metadata"
    papers: tuple[PaperEvidence, ...] = ()
    year_range: tuple[int, int] | None = None
    citation_spread: tuple[int, int] | None = None
    archetype_counts: tuple[tuple[str, int], ...] = ()
    abstract_excerpts: tuple[str, ...] = ()
    intent_counts: tuple[tuple[str, int], ...] = ()

    @model_validator(mode="after")
    def check_evidence(self) -> Self:
        _check_tier_boundary(
            self.evidence_tier,
            self.abstract_excerpts,
            self.intent_counts,
            self.papers,
        )
        return self


@dataclass(frozen=True, slots=True)
class NamedCluster:
    keyphrases: tuple[str, ...]
    label: ClusterLabel


class ClusterLabelCache(Protocol):
    async def get(self, cache_key: str) -> ClusterLabel | None: ...

    async def put(self, cache_key: str, label: ClusterLabel) -> None: ...


class ClusterSummarizer(Protocol):
    @property
    def model_id(self) -> str: ...

    async def summarize(self, cluster_input: ClusterNamingInput) -> ClusterLabel: ...


class InMemoryLabelCache:
    """Forgets the least recently used label once it is full.

    It has no lock, so use each instance from a single event loop only.
    """

    def __init__(self, max_entries: int = 10_000) -> None:
        if max_entries < 1:
            raise ValueError("max_entries must be positive")
        self._max_entries = max_entries
        self._labels: OrderedDict[str, ClusterLabel] = OrderedDict()

    async def get(self, cache_key: str) -> ClusterLabel | None:
        if cache_key in self._labels:
            self._labels.move_to_end(cache_key)
        return self._labels.get(cache_key)

    async def put(self, cache_key: str, label: ClusterLabel) -> None:
        self._labels[cache_key] = label
        self._labels.move_to_end(cache_key)
        if len(self._labels) > self._max_entries:
            self._labels.popitem(last=False)


class NullClusterSummarizer:
    """Labels a cluster with its keyphrases."""

    @property
    def model_id(self) -> str:
        return "ctfidf"

    async def summarize(self, cluster_input: ClusterNamingInput) -> ClusterLabel:
        return ClusterLabel(label=instant_label(cluster_input.keyphrases), label_source="ctfidf")


# Invalidate previous names when prompt evidence or validation changes.
_INPUT_VERSION = 4


def label_cache_key(cluster_input: ClusterNamingInput, prompt_version: str) -> str:
    """Address a label by all that its summarizer sees. Only the order of members is ignored."""
    content = [
        _INPUT_VERSION,
        prompt_version,
        cluster_input.evidence_tier,
        sorted(cluster_input.member_ids),
        cluster_input.keyphrases,
        cluster_input.titles,
        cluster_input.year_range,
        cluster_input.citation_spread,
        cluster_input.archetype_counts,
        cluster_input.parent_topic,
        cluster_input.sibling_keyphrases,
        cluster_input.child_keyphrases,
        cluster_input.abstract_excerpts,
        cluster_input.intent_counts,
    ]
    return sha256(json.dumps(content).encode()).hexdigest()


@dataclass(slots=True)
class _Waiters:
    count: int = 0
    generating: bool = False


class CachedClusterNamer:
    """Always names clusters from keyphrases, then replaces what a language model can improve.

    ``budget`` limits the seconds that one call waits for all generated labels. A cluster whose
    label is late or fails keeps its keyphrases, so naming never fails a graph. ``max_calls`` limits
    the calls to the summarizer per graph, failed ones included. Cached labels cost none and are
    still served when ``use_cache=True`` even if ``allow_llm=False`` (e.g. visitor rate-limited).
    """

    def __init__(
        self,
        summarizer: ClusterSummarizer | None = None,
        cache: ClusterLabelCache | None = None,
        *,
        prompt_version: str = "v1",
        budget: float = 5.0,
        concurrency: int = 8,
        max_titles: int = 8,
        max_calls: int = 20,
    ) -> None:
        if not 0 < budget < inf or min(concurrency, max_titles, max_calls) < 1:
            raise ValueError("budget and the other limits must be positive and finite")
        self._instant = NullClusterSummarizer()
        # Without a language model there is nothing to wait for.
        self._summarizer = None if isinstance(summarizer, NullClusterSummarizer) else summarizer
        self._cache = InMemoryLabelCache() if cache is None else cache
        self._prompt_version = prompt_version
        self._budget = budget
        self._concurrency = concurrency
        self._max_titles = max_titles
        self._max_calls = max_calls
        self._retry_after: OrderedDict[str, float] = OrderedDict()
        # Shared concurrency limit for upstream provider calls across all graphs on this worker.
        self._provider_slots = asyncio.Semaphore(concurrency)
        self._inflight: dict[str, tuple[asyncio.Task[ClusterLabel | None], _Waiters]] = {}

    @property
    def model_id(self) -> str | None:
        """The model behind labels whose source is llm."""
        return None if self._summarizer is None else self._summarizer.model_id

    async def name(
        self,
        layers: Sequence[Mapping[int, ClusterDocuments]],
        *,
        allow_llm: bool = False,
        use_cache: bool = True,
        budget: float | None = None,
    ) -> tuple[dict[int, NamedCluster], ...]:
        """Name every cluster, contrasting it with the others in its layer."""
        rich = self._summarizer is not None and (allow_llm or use_cache)
        inputs = await run_blocking(self.prepare_inputs, layers, rich=rich)
        return await self.name_prepared(
            inputs, allow_llm=allow_llm, use_cache=use_cache, budget=budget
        )

    async def name_prepared(
        self,
        inputs: Sequence[Mapping[int, ClusterNamingInput]],
        *,
        allow_llm: bool = False,
        use_cache: bool = True,
        budget: float | None = None,
    ) -> tuple[dict[int, NamedCluster], ...]:
        """Resolve labels for pre-extracted naming inputs (pure async I/O, no CPU blocking)."""
        labels: dict[str, ClusterLabel] = {}
        keys: dict[tuple[int, int], str] = {}

        def unchanged(depth: int, cluster: ClusterNamingInput) -> bool:
            parent = cluster.parent_id
            return (
                depth > 0
                and parent is not None
                and cluster.member_ids == inputs[depth - 1][parent].member_ids
            )

        fallbacks = [
            {cid: await self._instant.summarize(cluster) for cid, cluster in layer.items()}
            for layer in inputs
        ]

        def duplicates() -> set[str]:
            """Reserve fallback names before accepting any generated names in a family."""
            if not labels:
                return set()
            reserved: dict[tuple[int, int | None], Counter[str]] = {}
            for depth in reversed(range(len(inputs))):
                for cid, cluster in inputs[depth].items():
                    family = (depth - 1, cluster.parent_id)
                    if unchanged(depth, cluster):
                        # A single-child wrapper is hidden by the panel.
                        reserved[family] = reserved.get((depth, cid), Counter())
                    else:
                        reserved.setdefault(family, Counter()).update(_names(fallbacks[depth][cid]))

            rejected: set[str] = set()
            for (depth, cid), key in keys.items():
                family = reserved[depth - 1, inputs[depth][cid].parent_id]
                children = reserved.setdefault((depth, cid), Counter())
                fallback = _names(fallbacks[depth][cid])
                family.subtract(fallback)
                names = _names(labels[key]) if key in labels else fallback
                if key in labels and any(family[name] or children[name] for name in names):
                    rejected.add(key)
                    names = fallback
                family.update(names)
                children.update(names)
            return rejected

        effective_budget = self._budget if budget is None else min(self._budget, budget)
        if self._summarizer is not None and (allow_llm or use_cache) and effective_budget > 0:
            # Coarse layers first. Unchanged clusters inherit their parent's result.
            wanted: dict[str, ClusterNamingInput] = {}
            for depth, layer in enumerate(inputs):
                for cid, cluster in layer.items():
                    if (
                        cluster.titles
                        and len(cluster.member_ids) > 1
                        and not unchanged(depth, cluster)
                    ):
                        key = self._key(cluster, self._summarizer)
                        keys[depth, cid] = key
                        wanted[key] = cluster
            if wanted:
                await self._resolve(
                    self._summarizer,
                    wanted,
                    labels,
                    duplicates,
                    allow_generate=allow_llm,
                    budget=effective_budget,
                )
        for key in duplicates():
            del labels[key]
            if key not in self._retry_after:
                self._defer(key)

        named: list[dict[int, NamedCluster]] = []
        for depth, layer in enumerate(inputs):
            names: dict[int, NamedCluster] = {}
            for cid, cluster in layer.items():
                parent = cluster.parent_id
                if parent is not None and unchanged(depth, cluster):
                    names[cid] = named[-1][parent]
                    continue
                label = labels.get(keys.get((depth, cid), ""))
                names[cid] = NamedCluster(cluster.keyphrases, label or fallbacks[depth][cid])
            named.append(names)
        return tuple(named)

    def _defer(self, key: str) -> None:
        self._retry_after[key] = monotonic() + _FAILURE_TTL
        self._retry_after.move_to_end(key)
        if len(self._retry_after) > 10_000:
            self._retry_after.popitem(last=False)

    def prepare_inputs(
        self,
        layers: Sequence[Mapping[int, ClusterDocuments]],
        *,
        rich: bool | None = None,
    ) -> list[dict[int, ClusterNamingInput]]:
        """Extract c-TF-IDF keyphrases and, when rich naming is active, diverse evidence."""
        build_rich = (self._summarizer is not None) if rich is None else rich
        # c-TF-IDF and context both compare clusters. Never mix permissions in one graph.
        if len({docs.evidence_tier for layer in layers for docs in layer.values()}) > 1:
            raise ValueError("mixed evidence tiers")
        reader = _Reader()
        layer_phrases: list[dict[int, tuple[str, ...]]] = [
            _extract({key: docs.titles for key, docs in layer.items()}, TOP_K, reader)
            for layer in layers
        ]
        if not build_rich:
            return [
                {
                    cid: ClusterNamingInput(
                        member_ids=docs.member_ids,
                        keyphrases=layer_phrases[depth][cid],
                        titles=docs.titles[: self._max_titles],
                        evidence_tier=docs.evidence_tier,
                    )
                    for cid, docs in layer.items()
                }
                for depth, layer in enumerate(layers)
            ]

        layer_instant: list[dict[int, str]] = [
            {cid: instant_label(phrases) for cid, phrases in phrases_by_id.items()}
            for phrases_by_id in layer_phrases
        ]

        prepared: list[dict[int, ClusterNamingInput]] = []
        for depth, layer in enumerate(layers):
            phrases_by_id = layer_phrases[depth]
            instant_by_id = layer_instant[depth]

            # Derive context only from titles. Keep one extra peer to omit the cluster itself.
            peers: dict[int | None, set[str]] = {}
            for cid, docs in layer.items():
                if label := instant_by_id[cid]:
                    peers.setdefault(docs.parent_id, set()).add(label)
            sibling_topics = {parent: sorted(labels)[:6] for parent, labels in peers.items()}
            children: dict[int, list[str]] = {}
            if depth + 1 < len(layers):
                for child_id, child in layers[depth + 1].items():
                    if child.parent_id is not None and (
                        label := layer_instant[depth + 1][child_id]
                    ):
                        children.setdefault(child.parent_id, []).append(label)

            layer_inputs: dict[int, ClusterNamingInput] = {}
            for cid, docs in layer.items():
                if docs.papers:
                    selected = select_diverse_papers(docs.papers, limit=self._max_titles)
                    titles = tuple(p.title for p in selected)
                    excerpts = (
                        docs.abstract_excerpts
                        if docs.abstract_excerpts
                        else tuple(p.abstract_excerpt for p in selected if p.abstract_excerpt)
                    )
                else:
                    titles = docs.titles[: self._max_titles]
                    excerpts = docs.abstract_excerpts

                siblings = tuple(
                    topic
                    for topic in sibling_topics.get(docs.parent_id, ())
                    if topic != instant_by_id[cid]
                )[:5]
                child_topics = children.get(cid, [])
                layer_inputs[cid] = ClusterNamingInput(
                    member_ids=docs.member_ids,
                    keyphrases=phrases_by_id[cid],
                    parent_id=docs.parent_id,
                    titles=titles,
                    evidence_tier=docs.evidence_tier,
                    year_range=docs.year_range,
                    citation_spread=docs.citation_spread,
                    archetype_counts=docs.archetype_counts,
                    parent_topic=layer_instant[depth - 1].get(docs.parent_id)
                    if depth and docs.parent_id is not None
                    else None,
                    sibling_keyphrases=siblings,
                    child_keyphrases=tuple(sorted(set(child_topics))[:5])
                    if len(child_topics) > 1
                    else (),
                    abstract_excerpts=excerpts,
                    intent_counts=docs.intent_counts,
                )
            prepared.append(layer_inputs)
        return prepared

    def _key(self, cluster: ClusterNamingInput, summarizer: ClusterSummarizer | None) -> str:
        # A new model must not be credited with the old one's labels.
        model = None if summarizer is None else summarizer.model_id
        version = json.dumps([model, self._prompt_version])
        return label_cache_key(cluster, version)

    async def _resolve(
        self,
        summarizer: ClusterSummarizer,
        wanted: Mapping[str, ClusterNamingInput],
        labels: dict[str, ClusterLabel],
        duplicates: Callable[[], set[str]],
        *,
        allow_generate: bool,
        budget: float,
    ) -> None:
        """Look up cached labels and, if permitted, generate misses within the budget."""
        cache_slots = asyncio.Semaphore(self._concurrency)
        stale: dict[str, ClusterLabel] = {}

        async def look_up(key: str) -> None:
            async with cache_slots:
                if cached := await self._cached(key):
                    labels[key] = cached

        async def run_one(
            key: str, cluster: ClusterNamingInput, waiters: _Waiters
        ) -> ClusterLabel | None:
            try:
                async with self._provider_slots:
                    # An earlier miss may have completed while this request was queued.
                    cached = await self._cached(key)
                    if cached and cached != stale.get(key):
                        return cached
                    if self._retry_after.get(key, 0) > monotonic():
                        return None
                    waiters.generating = True
                    try:
                        label = _usable(await summarizer.summarize(cluster))
                    except Exception:
                        self._defer(key)
                        raise
                    finally:
                        waiters.generating = False
                    self._retry_after.pop(key, None)
            except Exception as error:
                _warn("summarizer", error)
                return None
            try:
                await self._cache.put(key, label)
            except Exception as error:
                _warn("label cache", error)
            return label

        async def generate(key: str, cluster: ClusterNamingInput) -> None:
            entry = self._inflight.get(key)
            if entry is None:
                waiters = _Waiters()
                task = asyncio.create_task(run_one(key, cluster, waiters))
                self._inflight[key] = (task, waiters)
            else:
                task, waiters = entry
            waiters.count += 1
            try:
                label = await asyncio.shield(task)
                if label is not None:
                    labels[key] = label
            finally:
                waiters.count -= 1
                if waiters.count == 0:
                    self._inflight.pop(key, None)
                    if not task.done():
                        # Only a provider call that exhausted the last waiter's budget failed.
                        if deadline.expired() and waiters.generating:
                            self._defer(key)
                        task.cancel()
                        try:
                            await task
                        except asyncio.CancelledError:
                            pass

        try:
            async with asyncio.timeout(budget) as deadline:
                async with asyncio.TaskGroup() as group:
                    for key in wanted:
                        group.create_task(look_up(key))
                if not allow_generate:
                    return
                # Only now is it known which clusters come first among those without a label.
                now = monotonic()
                # A cached pair rejected here may still be useful in another hierarchy.
                expired = {
                    k for k in labels if k in self._retry_after and self._retry_after[k] <= now
                }
                if expired:
                    stale = {k: labels.pop(k) for k in expired & duplicates()}
                missing = [
                    key
                    for key in wanted
                    if key not in labels and self._retry_after.get(key, 0) <= now
                ][: self._max_calls]
                async with asyncio.TaskGroup() as group:
                    for key in missing:
                        group.create_task(generate(key, wanted[key]))
        except TimeoutError as error:
            _warn("cache or summarizer", error)

    async def _cached(self, key: str) -> ClusterLabel | None:
        try:
            cached = await self._cache.get(key)
            return None if cached is None else _usable(cached)
        except Exception as error:
            _warn("label cache", error)
            return None


def _names(label: ClusterLabel) -> set[str]:
    return {name.casefold() for name in (label.label, label.long_label) if name}


def _usable(label: ClusterLabel) -> ClusterLabel:
    """Check what a model or a store returned, whatever its type says."""
    checked = ClusterLabel.model_validate(dict(label))
    if checked.label_source != "llm" or not checked.label:
        raise ValueError("no generated label")
    if _MARKUP.search(checked.label) or (checked.long_label and _MARKUP.search(checked.long_label)):
        raise ValueError("markup is not allowed in generated labels")
    return checked


def _warn(part: str, error: Exception) -> None:
    # Exception text can contain paper texts or upstream bodies.
    logger.warning("cluster naming: %s failed with %s", part, type(error).__name__)
