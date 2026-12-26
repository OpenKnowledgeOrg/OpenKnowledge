"""What the ingestion use cases need from outside."""

from __future__ import annotations

from collections.abc import AsyncIterable, Callable, Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Literal, Protocol
from uuid import UUID

from openknowledge_contracts.datasets import DatasetName, ReleaseId, ReleaseMetadata
from openknowledge_contracts.manifests import ManifestEntry, ObjectPath, ObjectRef, Producer
from openknowledge_core.ingestion.families import ArchiveFamily
from openknowledge_core.ingestion.measurement import LoadSnapshot
from openknowledge_core.ingestion.models import (
    AppliedRelease,
    ByteStream,
    CheckedStream,
    ContextCounts,
    ContextReleases,
    DatasetListing,
    DiffChain,
    Duplicates,
    JobOutcome,
    LiveTable,
    LoadObject,
    LoadRecord,
    PreparedLoad,
    ReleaseDocument,
    ShardJob,
    ShardLink,
    StoredObject,
    TableState,
)
from openknowledge_core.ingestion.read_tables import BuildReadTablesResult


class ReleaseCatalog(Protocol):
    async def list_releases(self) -> tuple[ReleaseId, ...]: ...

    async def resolve_release(self, selector: ReleaseId | Literal["latest"]) -> ReleaseMetadata:
        """Resolves ``latest`` to the explicit release id it stands for."""
        ...

    async def release_documents(self, release_id: ReleaseId) -> tuple[ReleaseDocument, ...]:
        """Files the source publishes about the release itself, to be archived verbatim."""
        ...

    async def list_dataset(self, release_id: ReleaseId, dataset: DatasetName) -> DatasetListing:
        """The dataset's metadata and a freshly signed link per shard."""
        ...

    async def list_diffs(
        self, start: ReleaseId, end: ReleaseId | Literal["latest"], dataset: DatasetName
    ) -> DiffChain:
        """The diffs from ``start`` to ``end`` in order, with freshly signed links."""
        ...


class ShardDownloader(Protocol):
    async def open(self, link: ShardLink) -> ByteStream:
        """Raises LinkExpired when the link no longer works."""
        ...


class ArtifactStore(Protocol):
    async def list_objects(self, prefix: ObjectPath) -> tuple[StoredObject, ...]:
        """List all objects under a scoped prefix, following every page."""
        ...

    async def stat(self, path: ObjectPath) -> StoredObject | None: ...

    async def create(
        self, path: ObjectPath, data: bytes, *, content_type: str
    ) -> StoredObject | None:
        """Create a small object, or return None and leave an existing one alone."""
        ...

    async def create_from_stream(
        self, path: ObjectPath, body: CheckedStream, *, content_type: str
    ) -> StoredObject | None:
        """Finalize the object only once ``body.chunks`` ended with ``body.completed`` set."""
        ...

    async def open_read(self, ref: ObjectRef) -> ByteStream:
        """Read exactly ``ref.generation``, or raise ObjectChanged if it is gone.

        The body ends with an error unless its bytes have the object's CRC32C, so whoever reads it
        to the end needs no check of its own.
        """
        ...


class TableLoader(Protocol):
    async def table(self, dataset: DatasetName) -> TableState: ...

    async def receipts(
        self, table: TableState, release: ReleaseId, *, prefix: str
    ) -> Mapping[str, LoadRecord]:
        """The receipt of each object of ``release`` archived under ``prefix``, by object."""
        ...

    async def stage(self, table: TableState, release: ReleaseId) -> TableState:
        """The empty staging copy of a staged table, or the one a run of ``release`` left.

        Raises TableRejected where the database cannot exchange tables.
        """
        ...

    async def swap(self, table: TableState) -> None:
        """Exchange the staging copy ``table`` loaded with the live table, then drop the old one.

        Given the live table, it only drops a staging copy left behind.
        """
        ...

    async def drop_leftover(self, table: TableState, held: ReleaseId) -> None:
        """Drop a staging copy of a staged table that holds no release newer than ``held``.

        A crash between the swap and its drop leaves the old release there; a copy of a newer
        release is a load to resume.
        """
        ...

    async def loaded(
        self, dataset: DatasetName, source_object: ObjectPath
    ) -> LoadRecord | None: ...

    async def load(self, request: LoadObject) -> int:
        """Insert every record of the object and return the rows written."""
        ...

    async def record(self, record: LoadRecord) -> None: ...

    async def live_rows(self, table: TableState, release: ReleaseId) -> int: ...

    async def broken_indexes(self, table: TableState, release: ReleaseId) -> int:
        """Live rows of ``release`` whose abstract index was unreadable and loaded empty."""
        ...

    async def duplicates(self, dataset: DatasetName, objects: Sequence[ObjectPath]) -> Duplicates:
        """Keys that repeat across the objects, which are read again."""
        ...

    async def mark_removed(self, dataset: DatasetName, release: ReleaseId) -> int:
        """Flag a snapshot table's keys ``release`` no longer lists and return the rows written."""
        ...


class AppliedReleases(Protocol):
    async def took(self, target: str, target_uuid: UUID, release: ReleaseId) -> bool: ...

    async def rebased(
        self, target: str, target_uuid: UUID, after: ReleaseId, through: ReleaseId
    ) -> bool:
        """Whether the table took a base release in ``(after, through]``."""
        ...

    async def record(self, applied: AppliedRelease) -> None: ...

    async def latest(self, target: str, target_uuid: UUID | None = None) -> AppliedRelease | None:
        """The last release recorded for the table, whatever UUID it had then.

        With ``target_uuid``, the last one recorded under that UUID.
        """
        ...


class ShardJobs(Protocol):
    async def submit(self, job: ShardJob) -> str:
        """Start one task per shard and return the job's name."""
        ...

    async def running(self, family: ArchiveFamily = ArchiveFamily.CORE) -> dict[str, bool]:
        """Return this family's active jobs; refuse foreign or unlabelled active downloads."""
        ...

    async def delete(self, name: str) -> None:
        """Delete the job, ending it."""
        ...

    async def wait(self, name: str) -> JobOutcome:
        """Return once the job has ended or is gone."""
        ...


class LoadObserver(Protocol):
    async def planned(self, prepared: PreparedLoad) -> None: ...

    async def started(self, entry: ManifestEntry) -> None: ...

    async def written(self, rows: int) -> None: ...


class LoadTelemetry(Protocol):
    async def snapshot(self, dataset: DatasetName) -> LoadSnapshot: ...


class ReadTables(Protocol):
    async def is_current(self, releases: Mapping[str, ReleaseId]) -> bool:
        """All live read tables have markers for their source releases and UUIDs."""
        ...

    async def reclaim(self) -> None:
        """Drop the staging copies a failed or interrupted build left behind."""
        ...

    async def build(
        self, producer: Producer, clock: Callable[[], datetime], *, full: bool = False
    ) -> BuildReadTablesResult:
        """Bring the read tables current, in place from diffs when possible, else rebuilt."""
        ...


class S2orcContexts(Protocol):
    """The table of sentences recovered from S2ORC, which each load replaces whole."""

    async def held(self) -> ContextReleases | None:
        """The releases the live table holds, or None while it is empty."""
        ...

    async def require_free(self, needed: int) -> None:
        """Refuse when the disk has fewer than ``needed`` bytes free."""
        ...

    async def stage(self) -> UUID:
        """Drop what earlier attempts left, create this one's empty copy and return its UUID."""
        ...

    async def load(
        self, releases: ContextReleases, source: ObjectPath, parquet: AsyncIterable[bytes]
    ) -> int:
        """Insert one file's sentences that S2 lacks into the copy and return the rows written."""
        ...

    async def staged(self) -> dict[str, ContextCounts]:
        """What the staging copy holds of each file."""
        ...

    async def swap(self) -> None:
        """Exchange the copy with the live table, then drop the old one."""
        ...


class ExportGuardSource(Protocol):
    """What a ClickHouse export checks before and after it reads, so it never mixes loads."""

    async def live_tables(self) -> dict[str, LiveTable]:
        """Each table the export reads, by name; a swap changes its UUID, a write its block."""
        ...

    async def running_writes(self) -> list[str]:
        """Running write query IDs, and unfinished mutations on the tables the export reads."""
        ...

    async def newest_papers_release(self) -> ReleaseId | None:
        """The newest ``source_release`` stored in ``papers``, deletion tombstones included."""
        ...

    async def pending_deltas(self) -> list[str]:
        """Kept read-table delta tables still present from an unfinished in-place update."""
        ...


class PartStore(ArtifactStore, Protocol):
    async def replace_file(
        self, path: ObjectPath, file: Path, *, content_type: str
    ) -> StoredObject:
        """Upload a local file, replacing any object at ``path``."""
        ...
