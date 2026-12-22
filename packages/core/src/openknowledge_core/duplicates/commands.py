"""Commands and results of duplicate input export and detection."""

from __future__ import annotations

from pathlib import Path
from typing import Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    NonNegativeFloat,
    NonNegativeInt,
    PositiveInt,
    model_validator,
)

from openknowledge_contracts.manifests import BucketName, ObjectPath
from openknowledge_core.duplicates.models import (
    DEFAULT_RULE_VERSION,
    DEFAULT_SAMPLE_SEED,
    PREFIX,
    DetectOptions,
    DetectPaths,
    DetectTelemetry,
    ExportId,
    OutputTag,
    PublishedTable,
    PublishPlan,
    RuleVersion,
    Sha256Hex,
    default_output_tag,
)


class ExportDuplicateInputs(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    bucket: BucketName
    export_id: ExportId

    def path(self, *parts: str) -> ObjectPath:
        return ObjectPath.under(self.bucket, PREFIX, self.export_id, *parts)


class ExportResult(BaseModel):
    manifest: ObjectPath
    rows: dict[str, int]


class DetectDuplicates(BaseModel):
    """Run the DuckDB duplicate detector on a local staged export directory."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    input_dir: Path
    output_dir: Path | None = None
    check_sample: bool = False
    build_id: int | None = None
    manifest_sha256: Sha256Hex | None = None
    rule_version: RuleVersion = DEFAULT_RULE_VERSION
    prior_items: tuple[Path, ...] = ()
    release_exclusions: Path | None = None
    memory_limit: str | None = None
    python_memory_budget: str | None = None
    threads: PositiveInt | None = None
    stage_workers: PositiveInt | None = None
    temp_dir: Path | None = None
    prev_groups: Path | None = None
    sample_seed: int = DEFAULT_SAMPLE_SEED
    judgments: tuple[Path, Path] | None = None
    human_answers: Path | None = None
    max_papers_parts: PositiveInt | None = None
    checkpoint_dir: Path | None = None
    checkpoint_sha256: Sha256Hex | None = None

    @model_validator(mode="after")
    def _validate_mode(self) -> Self:
        if (self.output_dir is None) == (not self.check_sample):
            raise ValueError("give exactly one of --output-dir or --check-sample")
        if (self.judgments or self.human_answers) and not self.manifest_sha256:
            raise ValueError(
                "reviews require --manifest-sha256 so staged parts are verified before hiding"
            )
        if self.check_sample and (
            self.judgments
            or self.human_answers
            or self.prior_items
            or self.release_exclusions
            or self.prev_groups
        ):
            raise ValueError("--check-sample cannot use reviews, exclusions or previous groups")
        if self.max_papers_parts is not None and (
            self.judgments or self.human_answers or self.release_exclusions
        ):
            raise ValueError(
                "--max-papers-parts subset mode cannot use reviews or release exclusions"
            )
        return self

    def to_options(self) -> DetectOptions:
        return DetectOptions(
            input_dir=self.input_dir,
            output_dir=self.output_dir,
            check_sample=self.check_sample,
            build_id=self.build_id,
            manifest_sha256=self.manifest_sha256,
            rule_version=self.rule_version,
            prior_items=self.prior_items,
            release_exclusions=self.release_exclusions,
            memory_limit=self.memory_limit,
            python_memory_budget=self.python_memory_budget,
            threads=self.threads,
            stage_workers=self.stage_workers,
            temp_dir=self.temp_dir,
            prev_groups=self.prev_groups,
            sample_seed=self.sample_seed,
            judgments=self.judgments,
            human_answers=self.human_answers,
            checkpoint_dir=self.checkpoint_dir,
            checkpoint_sha256=self.checkpoint_sha256,
            max_papers_parts=self.max_papers_parts,
        )


class DetectBatch(BaseModel):
    """Download from ``duplicates/input/<export_id>/``, detect, upload to ``duplicates/output/``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    bucket: BucketName
    export_id: ExportId
    rule_version: RuleVersion = DEFAULT_RULE_VERSION
    sample_seed: int = DEFAULT_SAMPLE_SEED
    manifest_sha256: Sha256Hex | None = None
    max_papers_parts: PositiveInt | None = None
    sample_only: bool = False
    output_tag: OutputTag | None = None
    memory_limit: str | None = None
    python_memory_budget: str | None = None
    threads: PositiveInt | None = None
    stage_workers: PositiveInt | None = None
    work_dir: Path | None = None
    temp_dir: Path | None = None

    @property
    def effective_output_tag(self) -> OutputTag | None:
        return default_output_tag(
            output_tag=self.output_tag,
            max_papers_parts=self.max_papers_parts,
            sample_only=self.sample_only,
        )

    @property
    def paths(self) -> DetectPaths:
        return DetectPaths(
            bucket=self.bucket,
            export_id=self.export_id,
            output_tag=self.effective_output_tag,
        )


class DetectResult(BaseModel):
    """Structured summary printed by local and Batch duplicate detection commands."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    export_id: str
    rule_version: str
    check_sample: bool = False
    subset_mode: bool = False
    papers_parts_used: NonNegativeInt
    papers_parts_total: NonNegativeInt
    papers: NonNegativeInt
    scored_pairs: NonNegativeInt
    filtered_lsh_non_matches: NonNegativeInt
    paper_groups_rows: NonNegativeInt = 0
    paper_links_rows: NonNegativeInt = 0
    paper_flags_rows: NonNegativeInt = 0
    hidden_records: NonNegativeInt = 0
    wall_seconds: NonNegativeFloat
    checkpoint_sha256: Sha256Hex | None = None
    peak_rss_bytes: NonNegativeInt
    duckdb_spill_peak_bytes: NonNegativeInt
    output_dir: str | None = None
    uploaded: tuple[str, ...] = ()
    counts_object: ObjectPath | None = None
    telemetry: DetectTelemetry


class PublishDuplicates(BaseModel):
    """Publish audited duplicate detection Parquet outputs to ClickHouse.

    Defaults to ``dry_run=True`` so callers must opt in explicitly to mutate ClickHouse.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    source_dir: Path
    gate_report: Path | None = None
    final_audit_answers: Path | None = None
    export_id: ExportId | None = None
    dry_run: bool = True


class PublishResult(BaseModel):
    """Structured outcome of an audit-gated duplicate table publication."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    dry_run: bool
    applied: bool
    export_id: ExportId
    build_id: PositiveInt = Field(lt=2**32)
    rule_version: RuleVersion
    manifest_sha256: Sha256Hex
    approved_hide_passes: tuple[str, ...]
    hidden_records: NonNegativeInt
    plan: PublishPlan
    published: tuple[PublishedTable, ...] = ()
