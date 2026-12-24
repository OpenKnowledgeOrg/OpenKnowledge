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
from typing import Annotated, Literal
from uuid import UUID, uuid4

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    NonNegativeFloat,
    NonNegativeInt,
    PositiveInt,
    StringConstraints,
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

    def model(self, file: str) -> ObjectPath:
        """A file of a tag run's classifier bundle, uploaded once by hand."""
        return self._at("model", file)

    def tags(self, shard: int) -> ObjectPath:
        return self._at("tags", f"{shard_name(shard)}.parquet")

    def tag_receipt(self, shard: int) -> ObjectPath:
        return self._at("tags", f"{shard_name(shard)}.receipt.json")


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


class EmbedJob(BaseModel):
    """Embed these shards of one run, one Batch task each."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    run: RunId
    bucket: BucketName
    shards: tuple[int, ...] = Field(min_length=1)
    image_digest: ImageDigest
    phase: Phase
    operation_id: UUID = Field(default_factory=uuid4)


TAG_SCHEMA = "ok-arch-v2"
MODEL_FORMAT = "ok-archetype-model-v1"
# The a0.4 archetype tags in the classifier's head order.
ARCHETYPE_TAGS: tuple[str, ...] = (
    "survey",
    "dataset_benchmark",
    "artifact",
    "opinion",
    "theoretical",
    "methodological",
    "empirical",
    "non_research",
    "interpretive",
)
CLASSES = ("none", "minor", "main")
# The fields of a bundle's meta.json that decide tags, hashed as calibration_sha256.
CALIBRATION_FIELDS = (
    "tags",
    "temperature",
    "thr_main",
    "thr_any",
    "temperature_title",
    "thr_main_title",
    "thr_any_title",
)


class ModelFile(BaseModel):
    """One file of a classifier bundle under ``embeddings/<run>/model/``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: Annotated[str, StringConstraints(pattern=r"^[a-z0-9_]+(/[a-z0-9_]+)?\.[a-z]+$")]
    sha256: Sha256Hex
    size: PositiveInt


class TagRunConfig(BaseModel):
    """Everything that changes a tag run's tags, hashed into every receipt.

    A tag run reads the exported text of an embedding run (``input_run``) and writes archetype
    tags of its own; it never writes under the embedding run.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    run: RunId
    input_run: RunId
    input_config_sha256: Sha256Hex
    """The embedding run's config, whose input receipts this run accepts."""
    model_format: Literal["ok-archetype-model-v1"]
    model_name: str
    model_id: str
    """The base encoder; its config and tokenizer are in the bundle, its weights are not used."""
    model_revision: Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{40}$")]
    model_files: tuple[ModelFile, ...]
    """The bundle, each file pinned by sha256; the run lock pins each by generation too."""
    calibration_sha256: Sha256Hex
    tags: tuple[str, ...]
    input_encoding: Literal["title-abstract-pair-v1"]
    """Title and abstract as a tokenizer pair, the abstract truncated; a title-only paper as its
    title alone, with the title-only temperature and thresholds, as the model was trained."""
    text_cleaning: Literal["collapse-whitespace-strip"]
    max_tokens: PositiveInt
    max_batch_tokens: PositiveInt
    dtype: Literal["bfloat16"]
    pooling: Literal["mean"]
    decision_rule: Literal["v05-thresholds-v1"]
    """Per-tag main and any thresholds, non_research alone or dropped, at least one main; the
    argmax decisions with the same two rules are written beside them."""
    schema_name: Literal["ok-arch-v2"]
    shard_width: PositiveInt

    @property
    def sha256(self) -> str:
        canonical = json.dumps(self.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode()).hexdigest()

    def file(self, name: str) -> ModelFile:
        return next(item for item in self.model_files if item.name == name)


ARCHETYPE_V05_S20261120 = TagRunConfig(
    run="archetype-v05-s20261120",
    input_run=GRANITE_R2_V1.run,
    input_config_sha256=GRANITE_R2_V1.sha256,
    model_format="ok-archetype-model-v1",
    model_name="v05_production_seed20261120",
    model_id="jhu-clsp/ettin-encoder-68m",
    model_revision="ac19ae4bc51093b31c475665ac872a936d056cc2",
    model_files=(
        ModelFile(
            name="meta.json",
            sha256="112877c553e337fa2c069e15dc9d30662259f5c4b8b70548a08e60bf9d64aa63",
            size=6796,
        ),
        ModelFile(
            name="seed20261120.pt",
            sha256="b560d08f8729a0635dee13de2880658aef11da7b51c97d6395a541051ff03033",
            size=272671103,
        ),
        ModelFile(
            name="base/config.json",
            sha256="0b8f2e4c6bff549b5c3fcfcb5da4265d1d24acd7e5159ae6956c7e85ac2de14e",
            size=1239,
        ),
        ModelFile(
            name="base/tokenizer.json",
            sha256="9fd55248d51d33976b324fc11592e28071da7d41e0e9401dfb7082e30574b7b1",
            size=2132967,
        ),
        ModelFile(
            name="base/tokenizer_config.json",
            sha256="3cd2017ff46d0a527e5d39cae39272eccfa1f19bb9f89b05d166aab2e38354e2",
            size=20810,
        ),
        ModelFile(
            name="base/special_tokens_map.json",
            sha256="ea97ecdbcc73713039d8d64dbb05e3689495c96657fbd9a18f5bed381be81049",
            size=694,
        ),
    ),
    calibration_sha256="e8718e3f74dae0e93c63565ea65a7b9b58df68d30574d2e16f3233167d3519b9",
    tags=ARCHETYPE_TAGS,
    input_encoding="title-abstract-pair-v1",
    text_cleaning="collapse-whitespace-strip",
    max_tokens=512,
    max_batch_tokens=32768,
    dtype="bfloat16",
    pooling="mean",
    decision_rule="v05-thresholds-v1",
    schema_name="ok-arch-v2",
    shard_width=GRANITE_R2_V1.shard_width,
)

TAG_RUNS: dict[str, TagRunConfig] = {ARCHETYPE_V05_S20261120.run: ARCHETYPE_V05_S20261120}


def tag_run_config(run: str) -> TagRunConfig:
    config = TAG_RUNS.get(run)
    if config is None:
        raise ValueError(f"no tag run {run!r}; known tag runs: {', '.join(sorted(TAG_RUNS))}")
    return config


class Calibration(BaseModel):
    """Temperature and per-tag thresholds for one input kind, from the bundle's meta.json."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    temperature: Annotated[float, Field(gt=0)]
    thr_main: tuple[float, ...]
    thr_any: tuple[float, ...]


class TagDocument(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: Literal[1] = 1
    run: RunId
    config_sha256: Sha256Hex


class TagRunLock(TagDocument):
    """Pins the image and every bundle file's generation, recorded at the first submission."""

    image_digest: ImageDigest
    model_generations: dict[str, PositiveInt]
    locked_at: AwareDatetime


class TagCheck(BaseModel):
    """What the task checked in its tags before it wrote the receipt; a failure writes none."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    probability_sum_error_max: NonNegativeFloat
    """Largest distance of a tag's three probabilities from summing to 1."""
    mains: dict[TextSource, dict[str, NonNegativeInt]]
    """Papers per text source with each tag decided main by the thresholds."""
    mains_argmax: dict[TextSource, dict[str, NonNegativeInt]]
    non_research: NonNegativeInt
    """Papers decided non_research (thresholds), which then carry no other tag."""


class TagReceipt(TagDocument):
    """Written last for a shard's tags; a shard without one counts as not done."""

    shard: NonNegativeInt
    input: ObjectBinding
    tags: ObjectBinding
    image_digest: ImageDigest
    model_generations: dict[str, PositiveInt]
    calibration_sha256: Sha256Hex
    rows: NonNegativeInt
    rows_by_text_source: dict[TextSource, NonNegativeInt]
    check: TagCheck
    metrics: ShardMetrics
    producer: Producer
    completed_at: AwareDatetime


class TagJob(BaseModel):
    """Tag these shards of one tag run, one Batch task each."""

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
