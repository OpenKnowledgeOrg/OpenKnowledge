"""Embedding runs: a fixed shard plan over the corpus, its receipts and its run configs.

A run embeds every paper with one model and one set of settings. Its shards are fixed ranges of
corpus IDs, so a later call with ``--shards all`` finds the shards a pilot already did by their
receipts and skips them. Every document a run writes carries the sha256 of its config, so
vectors of two configs never mix under one run.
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
    StrictBool,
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


class RunConfig(BaseModel):
    """Everything that changes a run's vectors or its shards, hashed into every receipt."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    run: RunId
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
    shard_width: PositiveInt
    pilot_modulus: PositiveInt
    pilot_residue: NonNegativeInt

    @property
    def sha256(self) -> str:
        canonical = json.dumps(self.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode()).hexdigest()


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


def pilot_shards(config: RunConfig, shards: int) -> tuple[int, ...]:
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

    config: RunConfig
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


class ValidationCheck(BaseModel):
    """What a validation found of one shard; only ``done`` ones have vectors."""

    model_config = ConfigDict(frozen=True)

    shard: NonNegativeInt
    status: Literal["done", "empty"]
    input_generation: PositiveInt | None = None
    vectors_generation: PositiveInt | None = None
    rows: NonNegativeInt | None = None
    int8_cosine_min: float | None = None
    norms: dict[TextSource, tuple[float, float, float]] | None = None

    @model_validator(mode="after")
    def _matches_its_status(self) -> Self:
        for value in (self.vectors_generation, self.rows):
            if (value is not None) != (self.status == "done"):
                raise ValueError("a done shard has a generation and rows, an empty one neither")
        return self


class ValidationReport(BaseModel):
    """``reports/validation-<name>.json``, which a load and a cleanup rely on."""

    model_config = ConfigDict(frozen=True)

    run: RunId
    config_sha256: Sha256Hex
    shards: tuple[NonNegativeInt, ...]
    passed: StrictBool
    failures: tuple[str, ...]
    checks: tuple[ValidationCheck, ...]
    """One per shard that is done or empty."""
    written_at: AwareDatetime

    @model_validator(mode="after")
    def _passed_without_failures(self) -> Self:
        if self.passed == bool(self.failures):
            raise ValueError("a validation passed if and only if it has no failures")
        if len({check.input_generation is not None for check in self.checks}) > 1:
            raise ValueError("either every check records input_generation or none does")
        return self

    def covers(self, config: RunConfig, shards: int) -> bool:
        """Whether it passed for every one of ``shards`` shards of ``config``'s run."""
        every = list(range(shards))
        return (
            self.passed
            and (self.run, self.config_sha256) == (config.run, config.sha256)
            and sorted(self.shards) == every
            and sorted(check.shard for check in self.checks) == every
        )


class EmbedJob(BaseModel):
    """Embed these shards of one run, one Batch task each."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    run: RunId
    bucket: BucketName
    shards: tuple[int, ...] = Field(min_length=1)
    image_digest: ImageDigest
    phase: Phase
    operation_id: UUID = Field(default_factory=uuid4)


class DiskSpace(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    total: PositiveInt
    used: NonNegativeInt
    """In bytes, with what running merges will still write."""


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
    citation_count: NonNegativeInt | None = None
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
    citation_count_min: NonNegativeInt | None = None
    """Inclusive minimum citation count."""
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
        citations = paper.citation_count
        return (
            (self.year_min is None or (year is not None and year >= self.year_min))
            and (self.year_max is None or (year is not None and year <= self.year_max))
            and (
                self.citation_count_min is None
                or (citations is not None and citations >= self.citation_count_min)
            )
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
