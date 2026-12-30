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

    @property
    def claim(self) -> ObjectPath:
        """Held by a tag run's one submission in progress."""
        return self._at("submission.json")

    def reader(self, slot: int) -> ObjectPath:
        """Names a tag run that reads this embedding run's exported text."""
        return self._at("readers", f"{slot:02d}.json")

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

    def model(self, classifier: str, file: str) -> ObjectPath:
        """A file of one of a tag run's classifier bundles, uploaded once by hand."""
        return self._at("model", classifier, file)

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


TAG_SCHEMA = "ok-arch-v2"
MODEL_FORMAT = "ok-archetype-model-v1"
# The a0.4 archetype tags in the classifiers' head order.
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
# The fields of a bundle's meta.json that decide tags, hashed as its calibration_sha256.
CALIBRATION_FIELDS = (
    "tags",
    "temperature",
    "thr_main",
    "thr_any",
    "temperature_title",
    "thr_main_title",
    "thr_any_title",
)
ClassifierId = Annotated[str, StringConstraints(pattern=r"^[a-z0-9][a-z0-9_]{2,62}$")]


class ModelFile(BaseModel):
    """One file of a classifier bundle under ``embeddings/<run>/model/<classifier>/``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: Annotated[str, StringConstraints(pattern=r"^[a-z0-9_]+(/[a-z0-9_]+)?\.[a-z]+$")]
    sha256: Sha256Hex
    size: PositiveInt


class ClassifierSpec(BaseModel):
    """One fine-tuned classifier of a tag run and the papers it tags, by input kind."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    classifier_id: ClassifierId
    """The bundle's name: artifact and seed, as ``v05_production_seed20261120``."""
    input_kind: InputKind
    """Every paper of this kind gets its tags from this classifier, and no other does."""
    weights_file: str
    files: tuple[ModelFile, ...] = Field(min_length=1)
    calibration_sha256: Sha256Hex
    calibration: Literal["main", "title"]
    """Which of the bundle's two calibrations applies: ``temperature`` and ``thr_*``, or the
    ``*_title`` fields fitted on title-only validation input."""
    max_tokens: PositiveInt

    @property
    def weights_sha256(self) -> str:
        return self.file(self.weights_file).sha256

    def file(self, name: str) -> ModelFile:
        return next(item for item in self.files if item.name == name)


class TagRunConfig(BaseModel):
    """Everything that changes a tag run's tags, hashed into every receipt.

    A tag run reads the exported text of an embedding run (``input_run``) and writes archetype
    tags of its own; it never writes under the embedding run. A finished shard is never written
    again: a changed model, calibration or rule is a new tag run with a new id.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    run: RunId
    corpus_release: Annotated[str, StringConstraints(pattern=r"^[a-z0-9][a-z0-9-]{2,62}$")]
    """The frozen corpus the input run read, written on every row."""
    input_run: RunId
    input_config_sha256: Sha256Hex
    """The embedding run's config, whose input receipts this run accepts."""
    input_releases: tuple[ReleaseId, ...] = Field(min_length=1)
    """The only releases an input receipt may name: the frozen corpus's."""
    model_format: Literal["ok-archetype-model-v1"]
    model_id: str
    """The base encoder; its config and tokenizer are in each bundle, its weights are not used."""
    model_revision: Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{40}$")]
    classifiers: tuple[ClassifierSpec, ...] = Field(min_length=1)
    tags: tuple[str, ...]
    input_encoding: Literal["title-abstract-pair-v1"]
    """Title and abstract as a tokenizer pair, the abstract truncated; a title-only paper as its
    title alone, as each classifier was trained."""
    text_cleaning: Literal["collapse-whitespace-strip"]
    max_batch_tokens: PositiveInt
    dtype: Literal["bfloat16"]
    pooling: Literal["mean"]
    decision_rule: Literal["v05-thresholds-v1"]
    """Per-tag main and any thresholds (``tags_tuned``) and argmax (``tags_argmax``), each with
    non_research alone or dropped and at least one main."""
    confidence_rule: Literal["min-main-prob-argmax-v1"]
    """A paper's confidence: the lowest p(main) among the tags argmax decides main."""
    unsure_below: Annotated[float, Field(gt=0, le=1)]
    unsure_input_kinds: tuple[InputKind, ...]
    """Papers of these kinds with a confidence below ``unsure_below`` are flagged unsure."""
    schema_name: Literal["ok-arch-v2"]
    shard_width: PositiveInt

    @property
    def sha256(self) -> str:
        canonical = json.dumps(self.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode()).hexdigest()

    def classifier_for(self, kind: InputKind) -> ClassifierSpec:
        found = [spec for spec in self.classifiers if spec.input_kind == kind]
        if len(found) != 1:
            raise ValueError(f"tag run {self.run} has {len(found)} classifiers for {kind}")
        return found[0]


# The base encoder's files at revision ac19ae4b: the same bytes in every v0.5 bundle.
BASE_FILES = (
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
)

V05_TITLE_ABSTRACT = ClassifierSpec(
    classifier_id="v05_production_seed20261120",
    input_kind="title_abstract",
    weights_file="seed20261120.pt",
    files=(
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
        *BASE_FILES,
    ),
    calibration_sha256="e8718e3f74dae0e93c63565ea65a7b9b58df68d30574d2e16f3233167d3519b9",
    calibration="main",
    max_tokens=512,
)
V05_TITLE_ONLY = ClassifierSpec(
    classifier_id="v05_title_production_seed20261119",
    input_kind="title_only",
    weights_file="seed20261119.pt",
    files=(
        ModelFile(
            name="meta.json",
            sha256="c9642ec267a84ccad79d3116972f707c5203158a1daadc07162623a20ba04a2a",
            size=6916,
        ),
        ModelFile(
            name="seed20261119.pt",
            sha256="645aa0a9f2ffdab2de888221068b8e4fa0cc785ddd5b4ff98ed291f98d07cf19",
            size=272671103,
        ),
        *BASE_FILES,
    ),
    calibration_sha256="891c08d00bbf1ac03177a07719ded9a21fa6764ecaf2d9a69e277da27ea2d4bd",
    calibration="title",
    max_tokens=64,
)

ARCHETYPE_V05_R1 = TagRunConfig(
    run="archetype-v05-r1",
    corpus_release="ok-corpus-2026-12-08",
    input_run=GRANITE_R2_V1.run,
    input_config_sha256=GRANITE_R2_V1.sha256,
    input_releases=("2026-12-08", "2026-10-14"),
    model_format="ok-archetype-model-v1",
    model_id="jhu-clsp/ettin-encoder-68m",
    model_revision="ac19ae4bc51093b31c475665ac872a936d056cc2",
    classifiers=(V05_TITLE_ABSTRACT, V05_TITLE_ONLY),
    tags=ARCHETYPE_TAGS,
    input_encoding="title-abstract-pair-v1",
    text_cleaning="collapse-whitespace-strip",
    max_batch_tokens=32768,
    dtype="bfloat16",
    pooling="mean",
    decision_rule="v05-thresholds-v1",
    confidence_rule="min-main-prob-argmax-v1",
    unsure_below=0.9,
    unsure_input_kinds=("title_only",),
    schema_name="ok-arch-v2",
    shard_width=GRANITE_R2_V1.shard_width,
)

TAG_RUNS: dict[str, TagRunConfig] = {ARCHETYPE_V05_R1.run: ARCHETYPE_V05_R1}


def tag_run_config(run: str) -> TagRunConfig:
    config = TAG_RUNS.get(run)
    if config is None:
        raise ValueError(f"no tag run {run!r}; known tag runs: {', '.join(sorted(TAG_RUNS))}")
    return config


class Calibration(BaseModel):
    """Temperature and per-tag thresholds of one classifier, from its bundle's meta.json."""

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
    """By ``<classifier>/<file>``."""
    locked_at: AwareDatetime


class TagClaim(TagDocument):
    """Exists while one ``tag`` command checks and submits, so that no second one does."""

    claim_id: UUID = Field(default_factory=uuid4)
    shards: str
    claimed_at: AwareDatetime


class TagReader(TagDocument):
    """Kept under the embedding run whose text ``run`` reads, for a cleanup by another image."""

    input_run: RunId
    registered_at: AwareDatetime


class ClassifierUse(BaseModel):
    """What one classifier did in a shard."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    input_kind: InputKind
    weights_sha256: Sha256Hex
    calibration_sha256: Sha256Hex
    rows: NonNegativeInt
    unsure: NonNegativeInt
    mains_argmax: dict[str, NonNegativeInt]
    """Papers with each tag decided main by argmax."""
    mains_tuned: dict[str, NonNegativeInt]


class TagCheck(BaseModel):
    """What the task checked in its tags before it wrote the receipt; a failure writes none."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    probability_sum_error_max: NonNegativeFloat
    """Largest distance of a tag's three probabilities from summing to 1."""
    classifiers: dict[str, ClassifierUse]
    """By classifier ID."""
    non_research: NonNegativeInt
    """Papers decided non_research by argmax, which then carry no other tag."""


class TagMetrics(ShardMetrics):
    host_memory_max_mib: NonNegativeFloat | None = None
    """The task process's peak resident memory, to hold against the task's memory limit."""


class TagReceipt(TagDocument):
    """Written once, last, for a shard's tags; a shard without one counts as not done."""

    shard: NonNegativeInt
    corpus_release: str
    input_releases: dict[str, ReleaseId]
    """What the input receipt says the tables held when the text was read."""
    input: ObjectBinding
    tags: ObjectBinding
    image_digest: ImageDigest
    model_generations: dict[str, PositiveInt]
    created_at: AwareDatetime
    """The ``created_at`` of every row of the shard."""
    rows: NonNegativeInt
    rows_by_text_source: dict[TextSource, NonNegativeInt]
    check: TagCheck
    metrics: TagMetrics
    producer: Producer
    completed_at: AwareDatetime


class TagValidationCheck(BaseModel):
    """What a tag validation found of one shard; only ``done`` ones have tags."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    shard: NonNegativeInt
    status: Literal["done", "empty"]
    tags_generation: PositiveInt | None = None
    rows: NonNegativeInt | None = None
    unsure: NonNegativeInt | None = None
    non_research: NonNegativeInt | None = None
    probability_sum_error_max: NonNegativeFloat | None = None

    @model_validator(mode="after")
    def _matches_its_status(self) -> Self:
        for value in (self.tags_generation, self.rows):
            if (value is not None) != (self.status == "done"):
                raise ValueError("a done shard has a generation and rows, an empty one neither")
        return self


class TagValidationReport(TagDocument):
    """A tag run's ``reports/validation-<name>.json``, which the input run's cleanup relies on."""

    corpus_release: str
    shards: tuple[NonNegativeInt, ...]
    passed: StrictBool
    failures: tuple[str, ...]
    checks: tuple[TagValidationCheck, ...]
    """One per shard that is done or empty."""
    written_at: AwareDatetime

    @model_validator(mode="after")
    def _passed_without_failures(self) -> Self:
        if self.passed == bool(self.failures):
            raise ValueError("a validation passed if and only if it has no failures")
        return self

    def covers(self, config: TagRunConfig, shards: int) -> bool:
        """Whether it passed for every one of ``shards`` shards of ``config``'s run."""
        every = list(range(shards))
        return (
            self.passed
            and (self.run, self.config_sha256) == (config.run, config.sha256)
            and sorted(self.shards) == every
            and sorted(check.shard for check in self.checks) == every
        )


class TagJob(BaseModel):
    """Tag these shards of one tag run, one Batch task each."""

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
