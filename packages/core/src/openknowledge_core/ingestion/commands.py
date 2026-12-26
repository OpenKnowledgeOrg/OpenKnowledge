"""Inputs and results of the ingestion use cases."""

from __future__ import annotations

from typing import Literal, Self

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    NonNegativeInt,
    PositiveInt,
    model_validator,
)

from openknowledge_contracts.datasets import DatasetName, DiffPart, ReleaseId, ShardRef
from openknowledge_contracts.manifests import BucketName, ObjectPath, ObjectPrefix
from openknowledge_contracts.tables.openalex import CONTRACTS as OPENALEX_CONTRACTS
from openknowledge_core.ingestion.models import AppliedRelease, ShardOutcome, check_diff
from openknowledge_core.ingestion.read_tables import BuildReadTablesResult

DEFAULT_PREFIX = "semantic-scholar"


class PinRelease(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    release: ReleaseId | Literal["latest"] = "latest"
    bucket: BucketName
    prefix: ObjectPrefix = DEFAULT_PREFIX


class PinnedRelease(BaseModel):
    model_config = ConfigDict(frozen=True)

    release_id: ReleaseId
    record: ObjectPath


class DownloadDataset(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    release: ReleaseId
    dataset: DatasetName
    bucket: BucketName
    prefix: ObjectPrefix = DEFAULT_PREFIX


class DownloadShard(BaseModel):
    """``shard`` indexes the archived inventory, whose order is fixed once it is written.

    With ``from_release`` and ``part``, it indexes that part of the diff in ``diff.json``.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    release: ReleaseId
    dataset: DatasetName
    shard: NonNegativeInt
    bucket: BucketName
    prefix: ObjectPrefix = DEFAULT_PREFIX
    from_release: ReleaseId | None = None
    part: DiffPart | None = None

    @model_validator(mode="after")
    def _diff(self) -> Self:
        check_diff(self.from_release, self.part, self.release)
        return self


class DownloadDiff(BaseModel):
    """One dataset's changes from ``from_release`` to ``release``, the release right after it."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    from_release: ReleaseId
    release: ReleaseId
    dataset: DatasetName
    bucket: BucketName
    prefix: ObjectPrefix = DEFAULT_PREFIX

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        if self.from_release >= self.release:
            raise ValueError("a diff must start from a release before the one it brings")
        return self


class DownloadDatasetResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    release_id: ReleaseId
    dataset: DatasetName
    shards: NonNegativeInt
    created: NonNegativeInt
    recovered: NonNegativeInt
    verified: NonNegativeInt
    inventory: ObjectPath
    manifest: ObjectPath


class DownloadShardResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    release_id: ReleaseId
    dataset: DatasetName
    index: NonNegativeInt
    shard: ShardRef
    outcome: ShardOutcome
    receipt: ObjectPath


class LoadDataset(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    release: ReleaseId
    dataset: DatasetName
    bucket: BucketName
    prefix: ObjectPrefix = DEFAULT_PREFIX


class LoadDatasetResult(BaseModel):
    """``removed`` counts the rows that flag keys a snapshot release no longer lists.

    A staged table is replaced whole, so it flags none.

    ``broken_indexes`` counts the live rows whose abstract index was unreadable, which loaded
    with an empty abstract.
    """

    model_config = ConfigDict(frozen=True)

    release_id: ReleaseId
    dataset: DatasetName
    table: str
    objects: NonNegativeInt
    loaded: NonNegativeInt
    already_loaded: NonNegativeInt
    live_rows: NonNegativeInt
    identical_duplicates: NonNegativeInt
    enriched_duplicates: NonNegativeInt = 0
    removed: NonNegativeInt
    broken_indexes: NonNegativeInt = 0
    manifest: ObjectPath


class LoadDiff(BaseModel):
    """One dataset's changes from ``from_release`` to ``release``, the release right after it."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    from_release: ReleaseId
    release: ReleaseId
    dataset: DatasetName
    bucket: BucketName
    prefix: ObjectPrefix = DEFAULT_PREFIX

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        if self.from_release >= self.release:
            raise ValueError("a diff must start from a release before the one it brings")
        return self


class LoadDiffResult(BaseModel):
    """``upserted`` and ``deleted`` count the records in the update and the delete files."""

    model_config = ConfigDict(frozen=True)

    from_release: ReleaseId
    release_id: ReleaseId
    dataset: DatasetName
    table: str
    objects: NonNegativeInt
    loaded: NonNegativeInt
    already_loaded: NonNegativeInt
    upserted: NonNegativeInt
    deleted: NonNegativeInt
    identical_duplicates: NonNegativeInt
    enriched_duplicates: NonNegativeInt = 0
    manifests: tuple[ObjectPath, ...]


class LoadS2orcContexts(BaseModel):
    """The citing sentences of one finished S2ORC v2 join, for the pairs S2 has no context for."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    bucket: BucketName
    prefix: ObjectPrefix
    expect_mentions: PositiveInt | None = None
    """The join counts mentions over all cohorts only, so this number comes from elsewhere."""


class LoadS2orcContextsResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    source_release: ReleaseId
    graph_release: ReleaseId
    pairs: NonNegativeInt
    mentions: NonNegativeInt


class BatchDownloadResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    release_id: ReleaseId
    dataset: DatasetName
    shards: NonNegativeInt
    jobs: tuple[str, ...]
    manifest: ObjectPath


class ArchiveRelease(BaseModel):
    """One OpenAlex release: every registered dataset, or only ``dataset``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    release: ReleaseId
    bucket: BucketName
    prefix: ObjectPrefix = "openalex"
    dataset: DatasetName | None = None


class ArchiveReleaseResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    release_id: ReleaseId
    datasets: tuple[BatchDownloadResult, ...]


class OpenAlexLoad(BaseModel):
    """Load selected OpenAlex tables or every table when no selection is given."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    release: ReleaseId
    bucket: BucketName
    prefix: ObjectPrefix = "openalex"
    datasets: tuple[str, ...] = ()

    @model_validator(mode="after")
    def _known_datasets(self) -> Self:
        if unknown := sorted(set(self.datasets) - OPENALEX_CONTRACTS.keys()):
            raise ValueError(
                f"unknown OpenAlex --dataset {', '.join(unknown)}. "
                f"Choose from {', '.join(OPENALEX_CONTRACTS)}"
            )
        return self


class OpenAlexLoadResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    sources: LoadDatasetResult | None = None
    works: LoadDatasetResult | None = None
    abstracts: LoadDatasetResult | None = None
    additional: dict[DatasetName, LoadDatasetResult] = Field(default_factory=dict)
    read_tables: BuildReadTablesResult | None = None
    read_tables_failure: str | None = None
    """Why the read-table build after the load failed; the load stays applied."""


class BatchDiffDownloadResult(BaseModel):
    """``manifests`` has one per part with files; a part without files has none."""

    model_config = ConfigDict(frozen=True)

    from_release: ReleaseId
    release_id: ReleaseId
    dataset: DatasetName
    updates: NonNegativeInt
    deletes: NonNegativeInt
    jobs: tuple[str, ...]
    manifests: tuple[ObjectPath, ...]


class WatchdogResult(BaseModel):
    """The last record of each table loaded too long ago, and the names of tables never loaded."""

    model_config = ConfigDict(frozen=True)

    checked_at: AwareDatetime
    stale: tuple[AppliedRelease, ...]
    never_loaded: tuple[str, ...]
