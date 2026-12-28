"""Embedding runs: a fixed shard plan over the corpus, its receipts and its run configs.

A run embeds every paper with one model and one set of settings. Its shards are fixed ranges of
corpus IDs, so a later call with ``--shards all`` finds the shards a pilot already did by their
receipts and skips them. Every document a run writes carries the sha256 of its config, so
vectors of two configs never mix under one run. A topic run has the same shards and exported
text, but only of the papers without an OpenAlex work, and a classifier in place of the encoder.
"""

from __future__ import annotations

import hashlib
import json
import re
from typing import Annotated, Literal, Self
from uuid import UUID, uuid4

import numpy as np
import numpy.typing as npt
from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    NonNegativeFloat,
    NonNegativeInt,
    PositiveInt,
    StringConstraints,
    model_validator,
)

from openknowledge_contracts.datasets import ReleaseId
from openknowledge_contracts.manifests import (
    BucketName,
    Crc32cBase64,
    ImageDigest,
    ObjectPath,
    Producer,
)

PREFIX = "embeddings"
SCHEMA = "ok-emb-v1"
INPUT_SCHEMA = "ok-input-v1"
FAMILY = "embedding-run"
"""The Batch label of embedding jobs, which keeps archive downloads from adopting them."""

RunId = Annotated[str, StringConstraints(pattern=r"^[a-z0-9][a-z0-9-]{1,38}[a-z0-9]$")]
Sha256Hex = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]

type TextSource = Literal["s2_abstract", "openalex_abstract", "title_only"]
type InputKind = Literal["title_abstract", "title_only"]
type Precision = Literal["fp16", "int8"]
type Phase = Literal["pilot", "rest"]

TEXT_SOURCES: tuple[TextSource, ...] = ("s2_abstract", "openalex_abstract", "title_only")
# Which text produced a vector: the input kind and the abstract's source, as one column too.
PROVENANCE: dict[TextSource, tuple[InputKind, str | None]] = {
    "s2_abstract": ("title_abstract", "s2"),
    "openalex_abstract": ("title_abstract", "openalex"),
    "title_only": ("title_only", None),
}


class BaseRunConfig(BaseModel):
    """What every kind of run has: its ID, its shards and the hash of its whole config."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    run: RunId
    shard_width: PositiveInt
    pilot_modulus: PositiveInt
    pilot_residue: NonNegativeInt

    @property
    def sha256(self) -> str:
        canonical = json.dumps(self.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode()).hexdigest()


class RunConfig(BaseRunConfig):
    """Everything that changes a run's vectors or its shards, hashed into every receipt."""

    model_id: str
    model_revision: Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{40}$")]
    weights_file: str
    weights_sha256: Sha256Hex
    input_rule: Literal["search-index-v1"]
    """Titles of live papers, abstracts from paper_abstract_best without OpenAlex abstracts of
    works several papers share, as the search index reads them."""
    text_cleaning: Literal["collapse-whitespace-strip"]
    template: str
    """``{title}`` and ``{abstract}``; a title-only text drops the abstract and the trailing
    `` |.`` and newlines, as the laptop benchmark rendered it."""
    max_tokens: PositiveInt
    dtype: Literal["float16"]
    pooling: Literal["cls"]
    normalise: bool
    dim: PositiveInt
    max_batch_tokens: PositiveInt
    """Padded tokens per batch; texts are bucketed by length within each text source."""
    precisions: tuple[Precision, ...]
    schema_name: Literal["ok-emb-v1"]
    provenance: dict[TextSource, tuple[InputKind, str | None]]


GRANITE_R2_V1 = RunConfig(
    run="granite-r2-v1",
    model_id="ibm-granite/granite-embedding-english-r2",
    model_revision="47ea694b257b703fee9253d75c2b1f2985180498",
    weights_file="model.safetensors",
    weights_sha256="23bd9625b32680f180703408ed9d8d7b3a9c1efe4c950111e3ae9d9695b21b29",
    input_rule="search-index-v1",
    text_cleaning="collapse-whitespace-strip",
    template="{title}\n{abstract}",
    max_tokens=512,
    dtype="float16",
    pooling="cls",
    normalise=False,
    dim=768,
    max_batch_tokens=32768,
    precisions=("fp16", "int8"),
    schema_name="ok-emb-v1",
    provenance=PROVENANCE,
    shard_width=100_000,
    pilot_modulus=240,
    pilot_residue=15,
)

RUNS: dict[str, RunConfig] = {GRANITE_R2_V1.run: GRANITE_R2_V1}


def run_config(run: str) -> RunConfig:
    config = RUNS.get(run)
    if config is None:
        raise ValueError(f"no run {run!r}; known runs: {', '.join(sorted(RUNS))}")
    return config


class ReleaseFile(BaseModel):
    """One file of a model's release, pinned so a task can check what it downloaded."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    size: PositiveInt
    sha256: Sha256Hex


class TopicRunConfig(BaseRunConfig):
    """Everything that changes a topic run's topics or its shards, hashed into every receipt."""

    model_id: str
    model_release: str
    model_revision: Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{40}$")]
    """A commit of the repository three after the release's tag, with the same ``v2/student``."""
    files: tuple[ReleaseFile, ...] = Field(min_length=1)
    paper_rule: Literal["no-chosen-work-v1"]
    """Live papers without a chosen work in paper_xwalk, their text read as ``search-index-v1``.
    The plan counts all live papers; the input receipts count these."""
    text_rule: Literal["openalex-work-text-v1"]
    """``collapse-whitespace-strip``, then the release's ``work_text`` without a venue."""
    max_tokens: PositiveInt
    dtype: Literal["bfloat16"]
    """The released weights as they are, not the FP8 of the release's ``score_vllm.py``."""
    classes: PositiveInt
    topics_per_paper: PositiveInt
    schema_name: Literal["ok-topic-v1"]


OPENALEX_TOPIC_V2_R1 = TopicRunConfig(
    run="openalex-topic-v2-r1",
    model_id="github.com/ourresearch/openalex-topic-classification",
    model_release="v2.0.0",
    model_revision="c99d2929dd28690d61b755bb78659f4fd3132b95",
    # The release's assets without their ``topic-classifier-v2__`` prefix, then the classes in the
    # order of the head, ``v2/data/topics/topics.json`` of the repository.
    files=(
        ReleaseFile(
            name="added_tokens.json",
            size=707,
            sha256="c0284b582e14987fbd3d5a2cb2bd139084371ed9acbae488829a1c900833c680",
        ),
        ReleaseFile(
            name="chat_template.jinja",
            size=4_168,
            sha256="a55ee1b1660128b7098723e0abcd92caa0788061051c62d51cbe87d9cf1974d8",
        ),
        ReleaseFile(
            name="config.json",
            size=1_531,
            sha256="dd8a3e5c3c3ca8cb904f57f5758e7071eb619362e786db5bf79e5cdb6be298f8",
        ),
        ReleaseFile(
            name="head.safetensors",
            size=74_024_780,
            sha256="aa5af3e3e50a32282653c3cdcf32975c9e1c19018d2e9986b7bab6b4dab6b03c",
        ),
        ReleaseFile(
            name="merges.txt",
            size=1_671_853,
            sha256="8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5",
        ),
        ReleaseFile(
            name="model-00001-of-00009.safetensors",
            size=1_831_889_016,
            sha256="38855d0db351c38c0c2b4626aba628e2d0adbd83e1be27fb41836f91fef4131e",
        ),
        ReleaseFile(
            name="model-00002-of-00009.safetensors",
            size=1_828_806_880,
            sha256="cb76c3fd883c31ed1693709146428a3b67f79d53c6dfcba5dae33713494e7d3c",
        ),
        ReleaseFile(
            name="model-00003-of-00009.safetensors",
            size=1_828_790_296,
            sha256="97f2ab37ead57b2d3e14380148fc942495fc10fcf363bbf00501caa7935e0654",
        ),
        ReleaseFile(
            name="model-00004-of-00009.safetensors",
            size=1_828_806_928,
            sha256="c70d0a97fae234739ce3e6b7de3c5c784d98d248f4d1ace9362495c509841d07",
        ),
        ReleaseFile(
            name="model-00005-of-00009.safetensors",
            size=1_845_583_096,
            sha256="e056ed4988516b527503b48551868be0617577d720d2bd75510396b886b7cad1",
        ),
        ReleaseFile(
            name="model-00006-of-00009.safetensors",
            size=1_828_806_928,
            sha256="b3f9d2f30dd0f514eeef27415fa6d36d4c03492bc4138e0c2d4a053b9d2fc14a",
        ),
        ReleaseFile(
            name="model-00007-of-00009.safetensors",
            size=1_828_806_936,
            sha256="ca21b4bcf57480aef9e935c27401e50d7ec765dcd444278c1ba4792906cb6ee6",
        ),
        ReleaseFile(
            name="model-00008-of-00009.safetensors",
            size=1_828_790_344,
            sha256="c60e08a2a27fa3deda04423bce31945f3570057d818c5101213ace677e8e9b5f",
        ),
        ReleaseFile(
            name="model-00009-of-00009.safetensors",
            size=486_574_072,
            sha256="353ecbdbdbaa297a9536f84368e3d32eee10c987db19f25336323a92f4ebcf00",
        ),
        ReleaseFile(
            name="model.safetensors.index.json",
            size=30_431,
            sha256="371ee9dd650cb542575b674bf5d08f284990683481d60b58484f3ff1e04ab72d",
        ),
        ReleaseFile(
            name="special_tokens_map.json",
            size=613,
            sha256="76862e765266b85aa9459767e33cbaf13970f327a0e88d1c65846c2ddd3a1ecd",
        ),
        ReleaseFile(
            name="tokenizer.json",
            size=11_422_920,
            sha256="adfb57087bf35878c5a8a3dd9d46a5fb97a47c3e4ff93330504adbea55772eda",
        ),
        ReleaseFile(
            name="tokenizer_config.json",
            size=5_404,
            sha256="443bfa629eb16387a12edbf92a76f6a6f10b2af3b53d87ba1550adfcf45f7fa0",
        ),
        ReleaseFile(
            name="vocab.json",
            size=2_776_833,
            sha256="ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910",
        ),
        ReleaseFile(
            name="topics.json",
            size=4_019_313,
            sha256="9d98f950bb26b0b6c4ae3458b83536db049668ee32492bcb9c8dbed1a1972c3c",
        ),
    ),
    paper_rule="no-chosen-work-v1",
    text_rule="openalex-work-text-v1",
    max_tokens=384,
    dtype="bfloat16",
    classes=4_517,
    topics_per_paper=3,
    schema_name="ok-topic-v1",
    shard_width=100_000,
    pilot_modulus=240,
    pilot_residue=15,
)

TOPIC_RUNS: dict[str, TopicRunConfig] = {OPENALEX_TOPIC_V2_R1.run: OPENALEX_TOPIC_V2_R1}

type InputConfig = RunConfig | TopicRunConfig


def input_config(run: str) -> InputConfig:
    """The config of a run of either kind, whose shards are planned and exported alike."""
    config = RUNS.get(run) or TOPIC_RUNS.get(run)
    if config is None:
        raise ValueError(
            f"no run {run!r}; embedding runs: {', '.join(sorted(RUNS))}; "
            f"topic runs: {', '.join(sorted(TOPIC_RUNS))}"
        )
    return config


class RunPaths(BaseModel):
    """Where a run keeps its documents: ``embeddings/<run>/`` in one bucket."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    bucket: BucketName
    run: RunId

    def _at(self, *parts: str) -> ObjectPath:
        return ObjectPath.under(self.bucket, PREFIX, self.run, *parts)

    @property
    def plan(self) -> ObjectPath:
        return self._at("plan.json")

    @property
    def lock(self) -> ObjectPath:
        return self._at("run.json")

    def input(self, shard: int) -> ObjectPath:
        return self._at("inputs", f"{shard_name(shard)}.parquet")

    def input_receipt(self, shard: int) -> ObjectPath:
        return self._at("inputs", f"{shard_name(shard)}.receipt.json")

    def vectors(self, shard: int) -> ObjectPath:
        return self._at("vectors", f"{shard_name(shard)}.parquet")

    def vector_receipt(self, shard: int) -> ObjectPath:
        return self._at("vectors", f"{shard_name(shard)}.receipt.json")

    def report(self, name: str) -> ObjectPath:
        return self._at("reports", name)


def shard_name(shard: int) -> str:
    return f"shard-{shard:06d}"


def pilot_shards(config: BaseRunConfig, shards: int) -> tuple[int, ...]:
    """Every ``pilot_modulus``-th shard from ``pilot_residue``: a sample spread over all IDs."""
    return tuple(range(config.pilot_residue, shards, config.pilot_modulus))


_SELECTOR = re.compile(r"^\d+(-\d+)?(,\d+(-\d+)?)*$")


def select_shards(selector: str, shards: int, pilot: tuple[int, ...]) -> tuple[int, ...]:
    """``pilot``, ``rest`` (all but the pilot), ``all``, or shards and ranges as ``15,100-199``."""
    if selector == "all":
        return tuple(range(shards))
    if selector == "pilot":
        return pilot
    if selector == "rest":
        chosen = set(pilot)
        return tuple(shard for shard in range(shards) if shard not in chosen)
    if not _SELECTOR.match(selector):
        raise ValueError("--shards takes pilot, rest, all, or shards and ranges such as 15,100-199")
    found: set[int] = set()
    for item in selector.split(","):
        low, _, high = item.partition("-")
        first, last = int(low), int(high or low)
        if first > last or last >= shards:
            raise ValueError(f"--shards {item} is not within the plan's shards 0-{shards - 1}")
        found.update(range(first, last + 1))
    return tuple(sorted(found))


def compact(shards: tuple[int, ...]) -> str:
    """Sorted shards as ranges, ``0-14,16-254``: a Batch task finds its own by its index."""
    ranges: list[str] = []
    start = previous = None
    for shard in sorted(shards):
        if previous is not None and shard == previous + 1:
            previous = shard
            continue
        if start is not None:
            ranges.append(str(start) if start == previous else f"{start}-{previous}")
        start = previous = shard
    if start is not None:
        ranges.append(str(start) if start == previous else f"{start}-{previous}")
    return ",".join(ranges)


def expand(compacted: str) -> tuple[int, ...]:
    if not compacted:
        return ()
    shards: list[int] = []
    for item in compacted.split(","):
        low, _, high = item.partition("-")
        shards.extend(range(int(low), int(high or low) + 1))
    return tuple(shards)


class Document(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: Literal[1] = 1
    run: RunId
    config_sha256: Sha256Hex


class ShardPlan(Document):
    """Written once by ``okp embeddings plan``; every later command reads its shards from it."""

    config: InputConfig = Field(discriminator="schema_name")
    max_corpusid: NonNegativeInt
    shards: PositiveInt
    """Shards ``0`` to ``shards - 1`` cover IDs up to ``max_corpusid``."""
    papers: dict[int, NonNegativeInt]
    """Live papers per shard when planned; shards without any are left out."""
    pilot: tuple[int, ...]
    planned_at: AwareDatetime
    producer: Producer

    @property
    def total(self) -> int:
        return sum(self.papers.values())


class RunLock(Document):
    """Pins the image every task of the run uses, recorded at its first submission."""

    image_digest: ImageDigest
    locked_at: AwareDatetime


class ObjectBinding(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    generation: PositiveInt
    size: NonNegativeInt
    crc32c: Crc32cBase64


class InputReceipt(Document):
    """Written after a shard's text, which it binds by generation and checksum."""

    shard: NonNegativeInt
    id_start: NonNegativeInt
    id_stop: NonNegativeInt
    """Exclusive."""
    input: ObjectBinding
    rows: NonNegativeInt
    rows_by_text_source: dict[TextSource, NonNegativeInt]
    empty_titles: NonNegativeInt
    """Rows whose title is empty once cleaned; they get no vector."""
    releases: dict[str, ReleaseId]
    """What the tables held while the shard was read, by applied-release target."""
    query_sha256: Sha256Hex
    producer: Producer
    completed_at: AwareDatetime


class SourceMetrics(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    papers: NonNegativeInt
    tokens: NonNegativeInt
    """Tokens fed to the model, at most ``max_tokens`` per paper."""
    padded_tokens: NonNegativeInt
    truncated: NonNegativeInt
    encode_seconds: NonNegativeFloat


class GpuStats(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    driver: str
    samples: NonNegativeInt
    utilisation_mean: NonNegativeFloat
    utilisation_p50: NonNegativeFloat
    utilisation_p95: NonNegativeFloat
    memory_max_mib: NonNegativeFloat
    power_mean_watts: NonNegativeFloat


class ShardMetrics(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    attempt: NonNegativeInt
    """``BATCH_TASK_RETRY_ATTEMPT``: attempts before this one, each lost to a preemption."""
    device: str
    versions: dict[str, str]
    read_seconds: NonNegativeFloat
    load_seconds: NonNegativeFloat
    encode_seconds: NonNegativeFloat
    write_seconds: NonNegativeFloat
    wall_seconds: NonNegativeFloat
    batches: NonNegativeInt
    by_text_source: dict[TextSource, SourceMetrics]
    gpu: GpuStats | None

    @property
    def papers(self) -> int:
        return sum(source.papers for source in self.by_text_source.values())

    @property
    def tokens(self) -> int:
        return sum(source.tokens for source in self.by_text_source.values())


class VectorCheck(BaseModel):
    """What the task checked in its vectors before it wrote the receipt; a failure writes none."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    int8_cosine_min: float | None
    """Lowest cosine of a dequantised int8 vector against its fp16 one."""
    norms: dict[TextSource, tuple[float, float, float]]
    """Per text source: the 0.1th percentile, median and 99.9th percentile of fp16 norms."""


class VectorReceipt(Document):
    """Written last for a shard's vectors; a shard without one counts as not done."""

    shard: NonNegativeInt
    input: ObjectBinding
    vectors: ObjectBinding
    image_digest: ImageDigest
    rows: NonNegativeInt
    rows_by_text_source: dict[TextSource, NonNegativeInt]
    check: VectorCheck
    metrics: ShardMetrics
    producer: Producer
    completed_at: AwareDatetime


class EmbedJob(BaseModel):
    """Embed these shards of one run, one Batch task each."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    run: RunId
    bucket: BucketName
    shards: tuple[int, ...] = Field(min_length=1)
    image_digest: ImageDigest
    phase: Phase
    operation_id: UUID = Field(default_factory=uuid4)


class JobSummary(BaseModel):
    model_config = ConfigDict(frozen=True)

    name: str
    state: str
    tasks: dict[str, int]
    """Tasks per state."""
    run_seconds: float | None
    labels: dict[str, str]


class EmbeddingBatch(BaseModel):
    """Vectors of a list of papers. It compares by identity, as arrays have no single equality."""

    model_config = ConfigDict(frozen=True, extra="forbid", arbitrary_types_allowed=True)

    model_id: str
    run: str | None
    dim: int
    normalized: Literal[True] = True
    """Every vector has length 1, or 0 where the model gave an all-zero one."""
    vectors: dict[int, npt.NDArray[np.float32]]
    """In the order first asked."""
    missing: tuple[int, ...]
    """IDs without a vector, in the order first asked."""
    text_sources: dict[int, TextSource] = Field(default_factory=dict[int, TextSource])
    """Which text gave each vector, where the provider knows."""
    shards_touched: int = 0
    """Shards the IDs fall in, whether or not those exist."""
    cache_hits: int = 0
    """Shards read from the cache."""

    def __eq__(self, other: object) -> bool:
        return self is other

    def __hash__(self) -> int:
        return id(self)


class PaperMetadataPayload(BaseModel):
    """What a vector store keeps beside a paper's vector to filter on; None is unknown."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    year: int | None = None
    fields: tuple[str, ...] = ()
    archetypes: tuple[str, ...] = ()
    is_open_access: bool | None = None
    has_abstract: bool | None = None


class VectorFilter(BaseModel):
    """Every condition that is set must hold; a paper whose value is unknown fails it."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    year_min: int | None = None
    year_max: int | None = None
    """Inclusive, like ``year_min``."""
    fields: Annotated[tuple[str, ...], Field(min_length=1)] | None = None
    """The paper has at least one of these."""
    archetypes: Annotated[tuple[str, ...], Field(min_length=1)] | None = None
    """The paper has at least one of these."""
    is_open_access: bool | None = None
    has_abstract: bool | None = None

    @model_validator(mode="after")
    def _years_in_order(self) -> Self:
        if self.year_min is not None and self.year_max is not None:
            if self.year_min > self.year_max:
                raise ValueError(f"year_min {self.year_min} is after year_max {self.year_max}")
        return self

    def matches(self, paper: PaperMetadataPayload) -> bool:
        year = paper.year
        return (
            (self.year_min is None or (year is not None and year >= self.year_min))
            and (self.year_max is None or (year is not None and year <= self.year_max))
            and (self.fields is None or not set(self.fields).isdisjoint(paper.fields))
            and (self.archetypes is None or not set(self.archetypes).isdisjoint(paper.archetypes))
            and (self.is_open_access is None or paper.is_open_access == self.is_open_access)
            and (self.has_abstract is None or paper.has_abstract == self.has_abstract)
        )


class ScoredHit(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    corpusid: int
    score: float
    """Cosine similarity to the query, or to the vector ``recommend`` searched with."""
