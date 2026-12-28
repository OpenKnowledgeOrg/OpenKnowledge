"""Name clusters at once from their papers' words, and optionally better with a language model."""

import asyncio
import html
import json
import logging
import re
from collections import Counter, OrderedDict
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from hashlib import sha256
from heapq import heapify, heappop
from math import inf, log
from typing import Annotated, Protocol

from pydantic import BaseModel, ConfigDict, StringConstraints, field_validator

from openknowledge_contracts.api import CorpusId
from openknowledge_contracts.graph import MAX_LABEL, MAX_SUMMARY, LabelSource
from services.http import run_blocking

logger = logging.getLogger("openknowledge.graph")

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
    word = word.lower().replace("’", "'").removesuffix("'s")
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
    key = _fold(word)
    if (
        word.lower() in _STOPWORDS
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
    summary: (
        Annotated[str, StringConstraints(strip_whitespace=True, max_length=MAX_SUMMARY)] | None
    ) = None
    label_source: LabelSource

    @field_validator("summary")
    @classmethod
    def drop_blank(cls, summary: str | None) -> str | None:
        return summary or None


class ClusterNamingInput(_Frozen):
    """What a summarizer sees of a cluster."""

    member_ids: tuple[CorpusId, ...]
    keyphrases: tuple[str, ...]
    # Titles of the first members, so callers put the most important papers first.
    titles: tuple[str, ...]


class ClusterDocuments(_Frozen):
    """Names come from titles alone, because public search can hide abstracts and TLDRs."""

    member_ids: tuple[CorpusId, ...]
    titles: tuple[str, ...]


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


# Part of every cache key. Raise it if what a summarizer sees changes, as in version 2, which no
# longer reads abstracts.
_INPUT_VERSION = 2


def label_cache_key(cluster_input: ClusterNamingInput, prompt_version: str) -> str:
    """Address a label by all that its summarizer sees. Only the order of members is ignored."""
    content = [
        _INPUT_VERSION,
        prompt_version,
        sorted(cluster_input.member_ids),
        cluster_input.keyphrases,
        cluster_input.titles,
    ]
    return sha256(json.dumps(content).encode()).hexdigest()


class CachedClusterNamer:
    """Always names clusters from keyphrases, then replaces what a language model can improve.

    ``budget`` limits the seconds that one call waits for all generated labels. A cluster whose
    label is late or fails keeps its keyphrases, so naming never fails a graph. ``max_calls`` limits
    the calls to the summarizer per graph, failed ones included. Cached labels cost none.
    """

    def __init__(
        self,
        summarizer: ClusterSummarizer | None = None,
        cache: ClusterLabelCache | None = None,
        *,
        prompt_version: str = "v1",
        budget: float = 5.0,
        concurrency: int = 8,
        max_titles: int = 20,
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

    @property
    def model_id(self) -> str | None:
        """The model behind labels whose source is llm."""
        return None if self._summarizer is None else self._summarizer.model_id

    async def name(
        self, layers: Sequence[Mapping[int, ClusterDocuments]], *, allow_llm: bool = False
    ) -> tuple[dict[int, NamedCluster], ...]:
        """Name every cluster, contrasting it with the others in its layer."""
        inputs = await run_blocking(self._prepare_inputs, layers)
        labels: dict[str, ClusterLabel] = {}
        if allow_llm and self._summarizer is not None:
            # Coarse layers first, in case the budget or the calls run out. One label serves a
            # cluster that a finer layer leaves whole, and a lone paper is not worth a model call.
            wanted = {
                self._key(cluster, self._summarizer): cluster
                for layer in inputs
                for cluster in layer.values()
                if cluster.titles and len(cluster.member_ids) > 1
            }
            await self._generate(self._summarizer, wanted, labels)
        named: list[dict[int, NamedCluster]] = []
        for layer in inputs:
            names: dict[int, NamedCluster] = {}
            for cluster_id, cluster in layer.items():
                label = labels.get(self._key(cluster, self._summarizer)) if labels else None
                names[cluster_id] = NamedCluster(
                    cluster.keyphrases, label or await self._instant.summarize(cluster)
                )
            named.append(names)
        return tuple(named)

    def _prepare_inputs(
        self, layers: Sequence[Mapping[int, ClusterDocuments]]
    ) -> list[dict[int, ClusterNamingInput]]:
        reader = _Reader()
        return [self._inputs(layer, reader) for layer in layers]

    def _inputs(
        self, layer: Mapping[int, ClusterDocuments], reader: _Reader
    ) -> dict[int, ClusterNamingInput]:
        phrases = _extract({key: docs.titles for key, docs in layer.items()}, TOP_K, reader)
        return {
            key: ClusterNamingInput(
                member_ids=docs.member_ids,
                keyphrases=phrases[key],
                titles=docs.titles[: self._max_titles],
            )
            for key, docs in layer.items()
        }

    def _key(self, cluster: ClusterNamingInput, summarizer: ClusterSummarizer | None) -> str:
        # A new model must not be credited with the old one's labels.
        model = None if summarizer is None else summarizer.model_id
        version = json.dumps([model, self._prompt_version])
        return label_cache_key(cluster, version)

    async def _generate(
        self,
        summarizer: ClusterSummarizer,
        wanted: Mapping[str, ClusterNamingInput],
        labels: dict[str, ClusterLabel],
    ) -> None:
        """Add the labels that are ready within the budget."""
        # The cache can be a remote store, so the slots limit its calls too.
        slots = asyncio.Semaphore(self._concurrency)

        async def look_up(key: str) -> None:
            async with slots:
                if cached := await self._cached(key):
                    labels[key] = cached

        async def generate(key: str, cluster: ClusterNamingInput) -> None:
            async with slots:
                try:
                    label = _usable(await summarizer.summarize(cluster))
                except Exception as error:
                    _warn("summarizer", error)
                    return
                labels[key] = label
                try:
                    await self._cache.put(key, label)
                except Exception as error:
                    _warn("label cache", error)

        try:
            async with asyncio.timeout(self._budget):
                async with asyncio.TaskGroup() as group:
                    for key in wanted:
                        group.create_task(look_up(key))
                # Only now is it known which clusters come first among those without a label.
                missing = [key for key in wanted if key not in labels][: self._max_calls]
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


def _usable(label: ClusterLabel) -> ClusterLabel:
    """Check what a model or a store returned, whatever its type says."""
    checked = ClusterLabel.model_validate(dict(label))
    if checked.label_source != "llm" or not checked.label:
        raise ValueError("no generated label")
    return checked


def _warn(part: str, error: Exception) -> None:
    # Exception text can contain paper texts or upstream bodies.
    logger.warning("cluster naming: %s failed with %s", part, type(error).__name__)
