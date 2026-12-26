"""What the duplicate detection reads and produces: live exports and Batch detection jobs."""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Literal, NamedTuple, get_args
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
from openknowledge_core.ingestion.exports import PARQUET
from openknowledge_core.ingestion.models import KeyRange, LiveTable, key_ranges

PREFIX = "duplicates/input"
OUTPUT_PREFIX = "duplicates/output"
DETECT_FAMILY = "duplicates-detect"
"""The Batch label of duplicate detection jobs, keeping archive downloads from adopting them."""
DEFAULT_RULE_VERSION = "v2.3"
DEFAULT_SAMPLE_SEED = 20261207

ExportId = Annotated[str, StringConstraints(pattern=r"^\d{8}$")]
"""``YYYYMMDD``, the build id the detection run takes over."""
Sha256Hex = Annotated[str, StringConstraints(pattern=r"^[0-9a-fA-F]{64}$")]
OutputTag = Annotated[str, StringConstraints(pattern=r"^[a-z0-9][a-z0-9-]{0,62}$")]
RuleVersion = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]{0,31}$")]


class ExportDataset(NamedTuple):
    name: str
    parts: int
    """Files the key range is split into, each written by its own query."""


DATASETS = (
    ExportDataset("papers", 64),
    ExportDataset("xwalk", 8),
    ExportDataset("abstracts", 8),
    ExportDataset("openalex_works", 16),
)

# The applied markers a manifest records, so a run can tell what it was built from.
RELEASE_TARGETS = (
    "papers",
    "paper_xwalk",
    "paper_xwalk@openalex_works",
    "paper_abstract_best",
    "paper_abstract_best@openalex_works",
    "openalex_works",
)
# Read tables built from papers, which may lag it by a build.
BUILT_FROM_PAPERS = ("paper_xwalk", "paper_abstract_best")

DUPLICATE_TABLES: tuple[Literal["paper_groups", "paper_links", "paper_flags"], ...] = (
    "paper_groups",
    "paper_links",
    "paper_flags",
)
type DuplicateTableName = Literal["paper_groups", "paper_links", "paper_flags"]

DetectMachineType = Literal[
    "n2-highmem-8",
    "n2-highmem-16",
    "n2-highmem-32",
    "n2-highmem-48",
]
ALLOWED_DETECT_MACHINE_TYPES: tuple[DetectMachineType, ...] = get_args(DetectMachineType)

__all__ = [
    "ALLOWED_DETECT_MACHINE_TYPES",
    "BUILT_FROM_PAPERS",
    "DATASETS",
    "DEFAULT_RULE_VERSION",
    "DEFAULT_SAMPLE_SEED",
    "DETECT_FAMILY",
    "DUPLICATE_TABLES",
    "OUTPUT_PREFIX",
    "PARQUET",
    "PREFIX",
    "RELEASE_TARGETS",
    "DetectCandidateCounts",
    "DetectJob",
    "DetectMachineType",
    "DetectOptions",
    "DetectPaths",
    "DetectSubsetInfo",
    "DetectTelemetry",
    "DuplicateTableName",
    "ExportDataset",
    "ExportFile",
    "ExportId",
    "ExportManifest",
    "KeyRange",
    "LiveTable",
    "OutputTag",
    "PublishGateEvidence",
    "PublishPlan",
    "PublishedTable",
    "RuleVersion",
    "Sha256Hex",
    "TablePublishSpec",
    "default_output_tag",
    "key_ranges",
    "safe_stage_suffix",
    "select_subset_parts",
]


def default_output_tag(
    *,
    output_tag: OutputTag | None,
    max_papers_parts: int | None,
    sample_only: bool,
) -> OutputTag | None:
    """Isolate non-full runs under a mode-specific prefix when no explicit tag is given."""
    if output_tag is not None:
        return output_tag
    if max_papers_parts is not None and sample_only:
        return f"subset-{max_papers_parts}-sample-only"
    if max_papers_parts is not None:
        return f"subset-{max_papers_parts}"
    if sample_only:
        return "sample-only"
    return None


class ExportFile(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    """Relative to the export, as ``<dataset>/part-NNNNN.parquet``."""
    rows: NonNegativeInt
    size: NonNegativeInt
    crc32c: Crc32cBase64
    generation: int
    key_start: NonNegativeInt
    key_stop: NonNegativeInt


class ExportManifest(BaseModel):
    """Written last: an export without one is incomplete, and its files are not to be read."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    export_id: ExportId
    started_at: AwareDatetime
    finished_at: AwareDatetime
    producer: Producer
    releases: dict[str, ReleaseId]
    behind_papers: tuple[str, ...]
    """Read tables built from an older papers release than the one ``papers`` holds."""
    rows: dict[str, NonNegativeInt]
    files: dict[str, tuple[ExportFile, ...]]


class DetectPaths(BaseModel):
    """Read-only inputs under ``duplicates/input/`` and outputs under ``duplicates/output/``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    bucket: BucketName
    export_id: ExportId
    output_tag: OutputTag | None = None

    def input(self, *parts: str) -> ObjectPath:
        return ObjectPath.under(self.bucket, PREFIX, self.export_id, *parts)

    def output(self, *parts: str) -> ObjectPath:
        if self.output_tag is not None:
            return ObjectPath.under(
                self.bucket, OUTPUT_PREFIX, self.export_id, self.output_tag, *parts
            )
        return ObjectPath.under(self.bucket, OUTPUT_PREFIX, self.export_id, *parts)


class DetectJob(BaseModel):
    """One Cloud Batch duplicate-detection job over a staged GCS export."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    bucket: BucketName
    export_id: ExportId
    image_digest: ImageDigest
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
    operation_id: UUID = Field(default_factory=uuid4)

    @property
    def mode(self) -> str:
        if self.max_papers_parts is not None:
            return "subset"
        if self.sample_only:
            return "sample"
        return "full"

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


class DetectSubsetInfo(BaseModel):
    """Shard/subset test-mode bounds and scaling factor against the full manifest."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    enabled: bool
    max_papers_parts: PositiveInt | None = None
    papers_parts_used: NonNegativeInt
    papers_parts_total: NonNegativeInt
    manifest_papers_total: NonNegativeInt
    subset_papers: NonNegativeInt
    corpus_scale_factor: float | None = None


class DetectCandidateCounts(BaseModel):
    """Candidate and output row counts collected during a detection run."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    papers_loaded: NonNegativeInt
    candidate_papers: NonNegativeInt
    candidate_pairs_bound: NonNegativeInt
    candidate_pairs: NonNegativeInt
    scored_pairs: NonNegativeInt
    p5_lsh_filtered: NonNegativeInt
    hidden_records: NonNegativeInt = 0
    work_groups: NonNegativeInt = 0
    links_rows: NonNegativeInt = 0
    flags_rows: NonNegativeInt = 0


class DetectTelemetry(BaseModel):
    """Wall-clock timings, peak RSS, DuckDB spill, and candidate counts for cost/memory sizing."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    phases_seconds: dict[str, NonNegativeFloat]
    peak_rss_bytes: NonNegativeInt
    duckdb_spill_peak_bytes: NonNegativeInt
    duckdb_spill_end_bytes: NonNegativeInt
    candidate_counts: DetectCandidateCounts
    subset: DetectSubsetInfo
    downloaded_parts: NonNegativeInt | None = None
    downloaded_bytes: NonNegativeInt | None = None
    uploaded_files: NonNegativeInt | None = None
    uploaded_bytes: NonNegativeInt | None = None
    stage_workers: NonNegativeInt | None = None
    phase_peak_rss_mb: dict[str, NonNegativeFloat] | None = None
    worker_peak_rss_bytes: NonNegativeInt | None = None


type DetectionProgress = Callable[[str, int | None, Path | None], None]


@dataclass(frozen=True)
class DetectOptions:
    """Adapter-level parameters for running local DuckDB duplicate detection."""

    input_dir: Path
    output_dir: Path | None = None
    check_sample: bool = False
    build_id: int | None = None
    manifest_sha256: str | None = None
    rule_version: str = DEFAULT_RULE_VERSION
    prior_items: tuple[Path, ...] = ()
    release_exclusions: Path | None = None
    memory_limit: str | None = None
    python_memory_budget: str | None = None
    threads: int | None = None
    stage_workers: int | None = None
    temp_dir: Path | None = None
    prev_groups: Path | None = None
    sample_seed: int = DEFAULT_SAMPLE_SEED
    judgments: tuple[Path, Path] | None = None
    human_answers: Path | None = None
    max_papers_parts: int | None = None
    progress: DetectionProgress | None = None
    checkpoint_dir: Path | None = None
    checkpoint_sha256: str | None = None


def select_subset_parts(
    manifest: ExportManifest, max_papers_parts: int
) -> dict[str, tuple[ExportFile, ...]]:
    """Select the first ``max_papers_parts`` paper shards and overlapping companion shards."""
    if max_papers_parts < 1:
        raise ValueError("max_papers_parts must be at least 1")
    papers_all = manifest.files["papers"]
    papers = papers_all[:max_papers_parts]
    key_start = papers[0].key_start
    key_stop = papers[-1].key_stop
    return {
        "papers": papers,
        "xwalk": tuple(
            part
            for part in manifest.files["xwalk"]
            if part.key_start < key_stop and part.key_stop > key_start
        ),
        "abstracts": tuple(
            part
            for part in manifest.files["abstracts"]
            if part.key_start < key_stop and part.key_stop > key_start
        ),
        "openalex_works": manifest.files["openalex_works"],
    }


def safe_stage_suffix(build_label: str) -> str:
    """Sanitize a build/export identifier for ClickHouse ``__stage_<suffix>`` table names."""
    cleaned = re.sub(r"[^A-Za-z0-9_]", "_", build_label).strip("_")
    if not cleaned:
        raise ValueError(f"Cannot build safe staging suffix from {build_label!r}")
    return cleaned


class PublishGateEvidence(BaseModel):
    """Audited two-stage release quality-gate report required before publishing to ClickHouse."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    export_id: ExportId
    build_id: PositiveInt = Field(lt=2**32)
    rule_version: RuleVersion
    manifest_sha256: Sha256Hex
    stage1_passed: bool
    stage2_passed: bool
    approved_hide_passes: tuple[str, ...] = ()
    """Blocking passes (e.g. 'P1', 'P2') approved for hiding by Stage 1; must match counts.json."""
    decision_sha256: Sha256Hex | None = None
    """Required when hidden_records > 0; must match counts.json final_audit.decision_sha256."""
    final_audit_answers_sha256: Sha256Hex | None = None
    """Required when hidden_records > 0; lowercase SHA-256 of the Stage 2 answers JSONL."""
    paper_groups_rows: NonNegativeInt
    paper_links_rows: NonNegativeInt
    paper_flags_rows: NonNegativeInt
    hidden_records: NonNegativeInt = 0
    release_exclusions_sha256: Sha256Hex | None = None
    """Required when hidden_records > 0; must match counts.json release_exclusions_sha256."""


class TablePublishSpec(BaseModel):
    """One duplicate-detection Parquet table staged and atomically swapped into ClickHouse."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    table: DuplicateTableName
    staging_prefix: str
    """Each publish attempt stages into ``<staging_prefix>_<attempt id>``."""
    parquet_path: Path
    sha256: Sha256Hex
    """The digest the audit gate validated; the publisher checks the bytes it streams against it."""
    expected_rows: NonNegativeInt
    materialize_projections: tuple[str, ...] = ()


class PublishPlan(BaseModel):
    """Validated publication plan passed from core to the ClickHouse publisher adapter."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    export_id: ExportId
    build_id: PositiveInt = Field(lt=2**32)
    rule_version: RuleVersion
    manifest_sha256: Sha256Hex
    approved_hide_passes: tuple[str, ...]
    hidden_records: NonNegativeInt
    tables: tuple[TablePublishSpec, ...]


class PublishedTable(BaseModel):
    """Post-swap live table state returned by ClickHouse after atomic publication."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    table: DuplicateTableName
    staging_table: str
    loaded_rows: NonNegativeInt
    live_rows: NonNegativeInt
    table_uuid: UUID
    projections_materialized: tuple[str, ...] = ()
