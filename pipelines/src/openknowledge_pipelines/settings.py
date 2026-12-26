from __future__ import annotations

from typing import Literal

from pydantic import (
    Field,
    HttpUrl,
    NonNegativeFloat,
    NonNegativeInt,
    PositiveFloat,
    PositiveInt,
    SecretStr,
    field_validator,
)
from pydantic_settings import BaseSettings, SettingsConfigDict

from openknowledge_contracts.manifests import BucketName, ImageDigest
from openknowledge_core.duplicates import DetectMachineType
from openknowledge_core.ingestion.coordinator import SyncCommand
from openknowledge_core.ingestion.models import ApiKey


class CommonSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="OKP_", extra="ignore", frozen=True, hide_input_in_errors=True
    )

    gcs_request_timeout_seconds: PositiveInt = 60
    gcs_min_transfer_bytes_per_second: PositiveInt = 256 * 1024
    gcs_api_root: str | None = None
    """A GCS emulator, which okp calls without credentials."""
    # Both task settings cover every task of a flow.
    task_retries: NonNegativeInt = 2
    task_retry_delay_seconds: NonNegativeFloat = 30.0
    image_digest: ImageDigest | None = None
    """The image digest okp records in receipts, manifests and load records."""
    download_connect_timeout_seconds: PositiveFloat = 30.0
    download_read_timeout_seconds: PositiveFloat = 300.0


class PipelineSettings(CommonSettings):
    s2_api_key: ApiKey = Field(validation_alias="S2_API_KEY")
    s2_api_url: HttpUrl = HttpUrl("https://api.semanticscholar.org/datasets/v1/")
    s2_request_interval_seconds: PositiveFloat = 1.0
    s2_attempts: PositiveInt = 8
    s2_backoff_seconds: PositiveFloat = 1.0
    s2_timeout_seconds: PositiveFloat = 30.0


class OpenAlexSettings(CommonSettings):
    openalex_base_url: HttpUrl = HttpUrl("https://openalex.s3.amazonaws.com/")
    openalex_timeout_seconds: PositiveFloat = 30.0


class ClickHouseSettings(CommonSettings):
    clickhouse_url: HttpUrl
    clickhouse_user: str = "openknowledge"
    clickhouse_password: SecretStr = Field(validation_alias="CLICKHOUSE_PASSWORD")
    clickhouse_read_timeout_seconds: PositiveFloat = 60.0
    """Per query of a read such as okp embeddings lookup, in place of the load timeout."""


class DuplicatesExportSettings(ClickHouseSettings):
    duplicates_bucket: BucketName
    """The bucket the export writes to, under ``duplicates/input/<export id>/``."""
    duplicates_read_bytes_per_second: PositiveInt = 60_000_000
    """Disk reads of one export query, the rate the read-only profile runs used."""
    duplicates_direct_io: bool = False
    """Read past the page cache, so the scan leaves DevTool's hot pages alone. Untested on prod."""
    duplicates_part_seconds: PositiveInt = 3600
    """Per part query, enforced by the server."""


class DetectBatchSettings(CommonSettings):
    """Cloud Batch job settings for duplicate detection."""

    duplicates_bucket: BucketName | None = None
    """Default curated bucket holding ``duplicates/input/`` and ``duplicates/output/``."""
    batch_project: str
    batch_region: str
    batch_network: str
    detect_batch_service_account: str
    detect_batch_subnetwork: str
    """A subnet with NAT: tasks run without external IPs."""
    detect_batch_image_repository: str
    """The pipelines image's repository; each job names its digest."""
    detect_batch_machine_type: DetectMachineType = "n2-highmem-16"
    """128 GB RAM default for full-corpus DuckDB detection; restricted to approved highmem types."""
    detect_batch_provisioning_model: Literal["SPOT", "STANDARD"] = "SPOT"
    detect_batch_max_run_seconds: PositiveInt = 12 * 60 * 60
    detect_batch_max_retries: int = Field(3, ge=0, le=10)
    """Retries after a preemption only; any other failure ends the task."""
    detect_batch_boot_disk_gb: PositiveInt = 100
    detect_batch_scratch_disk_gb: PositiveInt = 500
    """Attached pd-balanced scratch disk for staged Parquet inputs, DuckDB spill, and outputs."""
    detect_batch_scratch_mount_path: str = "/mnt/disks/scratch"


class DuplicatesPublishSettings(ClickHouseSettings):
    """``okp duplicates publish --apply``: stage, verify, and exchange duplicate tables."""

    clickhouse_timeout_seconds: PositiveFloat = 3600.0


class EmbedExportSettings(ClickHouseSettings):
    """``okp embeddings plan`` and ``export``: ClickHouse to the run's bucket."""

    embed_read_bytes_per_second: PositiveInt = 60_000_000
    """Disk reads of one export query, as for the duplicates export."""
    embed_direct_io: bool = False
    embed_part_seconds: PositiveInt = 3600
    """Per shard query, enforced by the server."""


class EmbedBatchSettings(CommonSettings):
    """``okp embeddings embed`` and ``report``: GPU Batch jobs of embedding runs."""

    batch_project: str
    batch_region: str
    batch_network: str
    embed_batch_service_account: str
    embed_batch_subnetwork: str
    """A subnet with NAT: tasks run without external IPs and fetch the GPU driver through it."""
    embed_batch_image_repository: str
    """The GPU image's repository; ``--image-digest`` names the digest once per run."""
    embed_batch_machine_type: str = "g2-standard-4"
    embed_batch_provisioning_model: Literal["SPOT", "STANDARD"] = "SPOT"
    embed_batch_parallelism: PositiveInt = 1
    """Tasks at once, bounded by the region's L4 quota."""
    embed_batch_max_run_seconds: PositiveInt = 2700
    """Per attempt of one shard: twice a full shard of abstracts at the laptop's speed."""
    embed_batch_max_retries: int = Field(2, ge=0, le=10)
    """Retries after a preemption; any other failure ends the task."""
    embed_batch_boot_disk_gb: PositiveInt = 64
    embed_batch_container_options: str = ""
    """Extra ``docker run`` options for the task's container, should the GPU need one."""


class VectorLoadSettings(ClickHouseSettings):
    """``okp embeddings load-vectors``: the run's bucket to ClickHouse, through this process."""

    clickhouse_timeout_seconds: PositiveFloat = 3600.0


class LoadSettings(ClickHouseSettings):
    clickhouse_raw_bucket: BucketName
    """The bucket the server's ``raw`` named collection reads."""
    clickhouse_timeout_seconds: PositiveFloat = 3600.0
    read_tables_max_delta_share: float = Field(0.1, gt=0, le=1)
    """Diffs touching more of a read table than this rebuild in full. Above 0.1, an update may
    drop more rows than a full rebuild is allowed to."""
    read_tables_max_delta_keys: PositiveInt = 100_000_000
    """Diffs touching more keys than this rebuild in full, since an update holds them in memory."""
    read_tables_memory_share: float | None = Field(None, ge=0.1, le=0.95)
    """Share of the ClickHouse server memory limit one read-table query may use. Unset keeps
    half of RAM, at most 0.6 of the limit, to leave room for queries running beside the build."""
    openalex_load_parallelism: int = Field(1, ge=1, le=8)
    """OpenAlex objects inserted at once; one insert must fit the memory limit beside the others."""


class WatchdogSettings(LoadSettings):
    watchdog_max_age_days: PositiveInt = 14
    """Days since its last load after which a table gets a ``watchdog stale`` line."""
    watchdog_timeout_seconds: PositiveFloat = 60.0
    """Per query, in place of the load timeout, which allows for an insert of hours."""


class SearchSettings(LoadSettings):
    opensearch_url: HttpUrl
    opensearch_user: str = "hub-indexer"
    opensearch_password: SecretStr = Field(validation_alias="OPENSEARCH_PASSWORD")
    opensearch_timeout_seconds: PositiveFloat = 60.0
    """Per request, where a bulk request carries about 5 MB."""
    index_base_parts: PositiveInt = 256
    index_diff_parts: PositiveInt = 36
    index_parallelism: int = Field(2, ge=1, le=6)
    """Spawned part workers; two reserves CPU for colocated OpenSearch. Hard cap six."""
    index_shards: PositiveInt = 5
    """Primary shards of an index that okp search index creates."""

    @field_validator("opensearch_url")
    @classmethod
    def _without_credentials(cls, url: HttpUrl) -> HttpUrl:
        if url.username is not None or url.password is not None:
            raise ValueError("must not carry a user or password")
        return url


class BatchJobSettings(CommonSettings):
    """What every source needs to run its downloads as Batch jobs.

    List it first among the bases: a later base would reset the required digest to optional.
    """

    image_digest: ImageDigest  # pyright: ignore[reportIncompatibleVariableOverride, reportGeneralTypeIssues]
    """Batch tasks run the image at this digest."""
    batch_project: str
    batch_region: str
    batch_service_account: str
    batch_network: str
    batch_subnetwork: str
    batch_image_repository: str
    batch_machine_type: str = "e2-standard-2"
    batch_parallelism: PositiveInt = 1
    batch_provisioning_model: Literal["SPOT", "STANDARD"] = "SPOT"
    batch_max_run_seconds: PositiveInt = 6 * 60 * 60
    batch_poll_seconds: PositiveFloat = 30.0
    batch_wait_timeout_seconds: PositiveFloat = 24 * 60 * 60


class BatchSettings(BatchJobSettings, PipelineSettings):  # pyright: ignore[reportIncompatibleVariableOverride]
    sync: SyncCommand | None = None

    batch_s2_key_secret: str
    """The Secret Manager version Batch puts in each task's S2_API_KEY."""


class OpenAlexBatchSettings(BatchJobSettings, OpenAlexSettings):  # pyright: ignore[reportIncompatibleVariableOverride]
    batch_openalex_parallelism: PositiveInt = 8
    """Tasks at once, bounded by the region's external-IP and Spot CPU quotas."""


class SyncSettings(BatchSettings, LoadSettings):  # pyright: ignore[reportIncompatibleVariableOverride]
    pass


class ScheduleSettings(CommonSettings):
    sync_schedule_enabled: bool = False
    openalex_check_schedule_enabled: bool = False
    """Each check downloads about 800 GB and reindexes every paper when a release is new."""


class CitationIntentSettings(CommonSettings):
    """``okp citation-intent score``: local or GPU packaged citation-intent scoring."""

    citation_intent_device: Literal["auto", "cpu", "mps", "cuda"] = "auto"
    citation_intent_batch_size: int = Field(default=32, ge=1, le=1024)
    citation_intent_require_gpu: bool = False
    citation_intent_allow_unapproved: bool = False
