"""Commands of embedding runs and what they report back."""

from __future__ import annotations

from typing import Annotated, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    NonNegativeInt,
    PositiveFloat,
    PositiveInt,
    StringConstraints,
    model_validator,
)

from openknowledge_contracts.manifests import BucketName, ImageDigest, ObjectPath
from openknowledge_core.embedding_runs.models import (
    RunConfig,
    RunId,
    RunPaths,
    TagRunConfig,
    run_config,
    tag_run_config,
)

Selector = Annotated[str, StringConstraints(min_length=1, max_length=4096)]
MAX_DISK_SHARE = 0.8
"""How full a load may make ClickHouse's disk, which other tables and their merges share."""
ReportName = Annotated[str, StringConstraints(pattern=r"^[a-z0-9][a-z0-9-]{0,62}$")]


class RunCommand(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    bucket: BucketName
    run: RunId

    @model_validator(mode="after")
    def _known(self) -> Self:
        run_config(self.run)
        return self

    @property
    def config(self) -> RunConfig:
        return run_config(self.run)

    @property
    def paths(self) -> RunPaths:
        return RunPaths(bucket=self.bucket, run=self.run)


class PlanRun(RunCommand):
    """Fix the run's shards over the whole corpus, once."""


class ExportInputs(RunCommand):
    """Export the text of each selected shard that has no valid input receipt."""

    shards: Selector


class EmbedShards(RunCommand):
    """Submit one Batch job for the selected shards that have inputs but no vectors yet."""

    shards: Selector
    image_digest: ImageDigest | None = None
    """Needed for the run's first job; later jobs take the digest it recorded."""
    max_tasks: PositiveInt
    max_vm_hours: PositiveFloat
    """Refuse a job whose every task could use all its attempts for longer than this."""


class EmbedShard(RunCommand):
    shard: NonNegativeInt


class ReportRun(RunCommand):
    shards: Selector
    name: ReportName
    jobs: tuple[str, ...] = Field(default=(), max_length=50)
    """Batch job names whose state and run time the report includes."""


class ValidateRun(RunCommand):
    shards: Selector
    name: ReportName


class CleanupInputs(RunCommand):
    """Delete the exported text once a validation of every shard has passed."""

    validation: ReportName = "all"


class TagCommand(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    bucket: BucketName
    run: RunId

    @model_validator(mode="after")
    def _known(self) -> Self:
        tag_run_config(self.run)
        return self

    @property
    def config(self) -> TagRunConfig:
        return tag_run_config(self.run)

    @property
    def paths(self) -> RunPaths:
        return RunPaths(bucket=self.bucket, run=self.run)

    @property
    def inputs(self) -> RunCommand:
        """The embedding run whose plan and exported text this tag run reads."""
        return RunCommand(bucket=self.bucket, run=self.config.input_run)


class TagShards(TagCommand):
    """Submit one Batch job for the selected shards that have inputs but no tags yet."""

    shards: Selector
    image_digest: ImageDigest | None = None
    """Needed for the run's first job; later jobs take the digest it recorded."""
    max_tasks: PositiveInt
    max_vm_hours: PositiveFloat


class TagShard(TagCommand):
    shard: NonNegativeInt


class ReportTags(TagCommand):
    shards: Selector
    name: ReportName
    jobs: tuple[str, ...] = Field(default=(), max_length=50)


class ValidateTags(TagCommand):
    shards: Selector
    name: ReportName


class TagResult(BaseModel):
    job: str | None
    submitted: tuple[int, ...]
    done: int
    """Selected shards that already have valid tags."""
    empty: int
    """Selected shards with no text to tag, which get no task."""
    worst_vm_hours: float


class TagShardResult(BaseModel):
    shard: int
    tags: ObjectPath
    rows: int
    skipped: bool


class LoadVectors(RunCommand):
    """Load the selected shards' int8 vectors into the table that lookups read."""

    shards: Selector
    validation: ReportName = "all"
    """A validation of every shard of the run, which must have passed."""
    max_disk_share: float = Field(MAX_DISK_SHARE, gt=0, le=MAX_DISK_SHARE)
    dry_run: bool = False


class PlanResult(BaseModel):
    plan: ObjectPath
    shards: int
    pilot: tuple[int, ...]
    papers: int
    pilot_papers: int


class ExportResult(BaseModel):
    selected: int
    exported: tuple[int, ...]
    skipped: int
    rows: int


class EmbedResult(BaseModel):
    job: str | None
    submitted: tuple[int, ...]
    done: int
    """Selected shards that already have valid vectors."""
    empty: int = 0
    """Selected shards with no text to embed, which get no task."""
    without_inputs: tuple[int, ...]
    worst_vm_hours: float


class EmbedShardResult(BaseModel):
    shard: int
    vectors: ObjectPath
    rows: int
    skipped: bool
    """The shard already had valid vectors, so nothing was computed."""


class ReportResult(BaseModel):
    json_path: ObjectPath
    markdown_path: ObjectPath
    shards_done: int
    shards_selected: int
    papers: int
    papers_per_second: float | None


class ValidateResult(BaseModel):
    report: ObjectPath
    shards: int
    passed: bool
    failures: tuple[str, ...]


class CleanupResult(BaseModel):
    deleted: int
    kept_receipts: int


class LoadVectorsResult(BaseModel):
    dry_run: bool
    selected: int
    already_loaded: int
    to_load: int
    """Shards this load inserted, or would insert if it is a dry run."""
    to_load_rows: int
    missing: str
    """Selected shards without current vectors, as ranges."""
    disk_share_before: float
    disk_share_at_most: float
    """With the rows to load and the most their merges take meanwhile."""
    refusals: tuple[str, ...]
    """Why a real run would stop before its first insert."""
