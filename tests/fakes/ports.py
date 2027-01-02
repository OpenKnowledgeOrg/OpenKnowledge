"""In-memory core ports, with FakeStore checked against the GCS adapter by test_port_contracts."""

from __future__ import annotations

import asyncio
import gzip
from collections.abc import AsyncGenerator, Mapping, Sequence
from contextlib import aclosing
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Literal
from uuid import UUID

import pyarrow as pa
import pyarrow.parquet as pq
from pydantic import SecretStr

from openknowledge_contracts.datasets import DatasetSummary, ReleaseId, ReleaseMetadata, ShardRef
from openknowledge_contracts.manifests import ObjectPath, ObjectRef, Producer
from openknowledge_contracts.tables.contract import UpdateMode
from openknowledge_core.embeddings import ConvertJob
from openknowledge_core.ingestion.commands import DownloadDataset, DownloadDiff, DownloadShard
from openknowledge_core.ingestion.errors import (
    IncompleteTransfer,
    IngestionError,
    LinkExpired,
    ObjectChanged,
    SourceUnavailable,
)
from openknowledge_core.ingestion.families import ArchiveFamily
from openknowledge_core.ingestion.models import (
    AppliedRelease,
    ByteStream,
    CheckedStream,
    DatasetListing,
    DiffChain,
    DiffListing,
    Duplicates,
    JobOutcome,
    LoadObject,
    LoadRecord,
    Operation,
    ReleaseDocument,
    ShardJob,
    ShardLink,
    StoredObject,
    TableState,
)
from openknowledge_core.ingestion.service import DownloadDatasetService
from openknowledge_core.search.errors import BulkRefused
from openknowledge_core.search.models import (
    AbstractRow,
    BestAbstractRow,
    BulkOperation,
    DeleteDocument,
    PaperRow,
    SourceRows,
)
from openknowledge_core.search.service import document_operation
from tests.fakes.checksums import crc32c_b64, md5_b64

RELEASE = "2026-10-06"
PRODUCER = Producer(
    transform="verbatim", transform_version=1, software_version="0.1.0", image_digest=None
)
STEP = 1000


def gz(payload: bytes) -> bytes:
    return gzip.compress(payload, mtime=0)


def parquet(rows: int, row_group_size: int | None = None) -> bytes:
    sink = pa.BufferOutputStream()
    table = pa.table({"id": [f"https://openalex.org/W{i}" for i in range(1, rows + 1)]})  # pyright: ignore[reportUnknownMemberType]
    pq.write_table(table, sink, row_group_size=row_group_size)  # pyright: ignore[reportUnknownMemberType]
    return sink.getvalue().to_pybytes()


PAPERS = {"part-0.gz": gz(b'{"id": 1}\n'), "part-1.gz": gz(b'{"id": 2}\n' * 50)}
COMMAND = DownloadDataset(release=RELEASE, dataset="papers", bucket="raw", prefix="s2")
NEXT = "2026-10-13"
DIFF = DownloadDiff(from_release=RELEASE, release=NEXT, dataset="papers", bucket="raw", prefix="s2")


def clock() -> datetime:
    return datetime(2026, 10, 10, 12, 0, tzinfo=UTC)


def applied_release(table: str, release: str, age: timedelta) -> AppliedRelease:
    """A record of ``release`` applied to ``table``, ``age`` before ``clock()``."""
    return AppliedRelease(
        target=table,
        target_uuid=UUID(int=1),
        release=release,
        from_release=None,
        software_version=PRODUCER.software_version,
        image_digest=None,
        applied_at=clock() - age,
    )


def body_of(data: bytes, *, error: Exception | None = None, complete: bool = True) -> CheckedStream:
    """A body as core hands it to a store: ``completed`` is set after the last chunk."""

    async def chunks() -> AsyncGenerator[bytes, None]:
        for start in range(0, len(data), STEP):
            yield data[start : start + STEP]
        if error is not None:
            raise error
        body.completed = complete

    body = CheckedStream(size=len(data), chunks=chunks())
    return body


class FakeSource:
    """Semantic Scholar's API and its file host: the catalog and the downloader in one."""

    def __init__(self) -> None:
        self.releases = [RELEASE]
        self.files: dict[str, dict[str, bytes]] = {}
        self.documents: tuple[ReleaseDocument, ...] = ()
        self.readme = "Terms of use for the release."
        self.listings = 0
        self.resolved: list[str] = []
        self.opened: list[str] = []
        self.expired_listings: set[int] = set()
        self.unavailable: list[str] = []
        self.cut: set[str] = set()
        self.declared: dict[str, int | None] = {}
        self.records: dict[str, int] = {}
        self.sizes: dict[str, int] = {}
        self.reorder = False
        self.diffs: dict[str, list[tuple[str, str, list[str], list[str]]]] = {}
        self.diff_files: dict[str, bytes] = {}

    def add(self, dataset: str, name: str, data: bytes) -> None:
        self.files.setdefault(dataset, {})[name] = data

    def add_diff(
        self, dataset: str, old: str, new: str, updates: dict[str, bytes], deletes: dict[str, bytes]
    ) -> None:
        for part, files in (("updates", updates), ("deletes", deletes)):
            for name, data in files.items():
                self.diff_files[diff_ref(part, old, new, dataset, name).source_path] = data
        self.diffs.setdefault(dataset, []).append((old, new, list(updates), list(deletes)))

    async def list_releases(self) -> tuple[str, ...]:
        return tuple(self.releases)

    async def resolve_release(self, selector: str | Literal["latest"]) -> ReleaseMetadata:
        self.resolved.append(selector)
        release_id = self.releases[-1] if selector == "latest" else selector
        return ReleaseMetadata.model_validate(
            {
                "release_id": release_id,
                "README": self.readme,
                "license_notes": "ODC-BY for most datasets",
                "datasets": [
                    {"name": name, "description": f"The {name} dataset", "README": f"About {name}"}
                    for name in self.files
                ],
            }
        )

    async def release_documents(self, release_id: str) -> tuple[ReleaseDocument, ...]:
        return self.documents

    async def list_dataset(self, release_id: str, dataset: str) -> DatasetListing:
        self.listings += 1
        names = list(self.files[dataset])
        if self.reorder and self.listings > 1:
            names.reverse()
        links = tuple(
            ShardLink(
                shard=shard_ref(dataset, name),
                url=SecretStr(
                    f"https://files.test{shard_ref(dataset, name).source_path}"
                    f"?AWSAccessKeyId=AKIAFAKE&Signature=secret{self.listings}"
                ),
                size=self.sizes.get(name),
                records=self.records.get(name),
            )
            for name in names
        )
        summary = DatasetSummary.model_validate(
            {
                "name": dataset,
                "description": f"The {dataset} dataset",
                "README": f"About {dataset}",
                "citation": "Kinney et al. 2023",
            }
        )
        return DatasetListing(summary=summary, links=links)

    async def list_diffs(self, start: str, end: str, dataset: str) -> DiffChain:
        self.listings += 1
        end = self.releases[-1] if end == "latest" else end
        return DiffChain(
            dataset=dataset,
            diffs=tuple(
                DiffListing(
                    from_release=old,
                    release_id=new,
                    updates=tuple(
                        self._link(diff_ref("updates", old, new, dataset, name)) for name in updates
                    ),
                    deletes=tuple(
                        self._link(diff_ref("deletes", old, new, dataset, name)) for name in deletes
                    ),
                )
                for old, new, updates, deletes in self.diffs.get(dataset, [])
                if start <= old and new <= end
            ),
        )

    def _link(self, shard: ShardRef) -> ShardLink:
        url = f"https://files.test{shard.source_path}?Signature=secret{self.listings}"
        return ShardLink(shard=shard, url=SecretStr(url))

    async def open(self, link: ShardLink) -> ByteStream:
        shard = link.shard
        self.opened.append(shard.file_name)
        listing = int(link.url.get_secret_value().rsplit("secret", 1)[1])
        if listing in self.expired_listings:
            raise LinkExpired(f"HTTP 403 from https://files.test{shard.source_path}")
        if shard.file_name in self.unavailable:
            self.unavailable.remove(shard.file_name)
            raise SourceUnavailable(f"HTTP 503 from https://files.test{shard.source_path}")
        data = self.diff_files.get(shard.source_path)
        if data is None:
            dataset, name = shard.source_path.removeprefix(f"/staging/{RELEASE}/").split("/", 1)
            data = self.files[dataset][name]
        size = self.declared.get(shard.file_name, len(data))
        return ByteStream(expected_size=size, chunks=self._chunks(shard.file_name, data))

    async def _chunks(self, name: str, data: bytes) -> AsyncGenerator[bytes, None]:
        if name in self.cut:
            self.cut.discard(name)
            yield data[: len(data) // 2]
            raise SourceUnavailable(f"GET https://files.test/{name}: ReadError while streaming")
        for start in range(0, len(data), STEP):
            yield data[start : start + STEP]


def shard_ref(dataset: str, name: str) -> ShardRef:
    return ShardRef(
        source_path=f"/staging/{RELEASE}/{dataset}/{name}", file_name=name.rsplit("/", 1)[-1]
    )


def diff_ref(part: str, old: str, new: str, dataset: str, name: str) -> ShardRef:
    return ShardRef(source_path=f"/{part}/{old}-to-{new}/{dataset}/{name}", file_name=name)


@dataclass
class _Object:
    data: bytes
    generation: int


class FakeStore:
    """GCS as the create-only account sees it, where ``put`` and ``remove`` play another writer."""

    def __init__(self) -> None:
        self.objects: dict[str, _Object] = {}
        self.content_types: dict[str, str] = {}
        self.reads: list[str] = []
        self.md5_override: dict[str, str | None] = {}
        self.crc32c_override: dict[str, str] = {}
        self.appears_during_upload: dict[str, bytes] = {}
        self.appears_before_create: dict[str, bytes] = {}
        self._generation = 1_000

    def put(self, path: ObjectPath, data: bytes) -> int:
        self._generation += 1
        self.objects[str(path)] = _Object(data, self._generation)
        return self._generation

    def remove(self, path: ObjectPath) -> None:
        del self.objects[str(path)]

    def data(self, path: ObjectPath) -> bytes:
        return self.objects[str(path)].data

    def generation(self, path: ObjectPath) -> int:
        return self.objects[str(path)].generation

    def _stored(self, path: ObjectPath) -> StoredObject:
        stored = self.objects[str(path)]
        return StoredObject(
            ref=ObjectRef(path=path, generation=stored.generation),
            size=len(stored.data),
            md5=self.md5_override.get(str(path), md5_b64(stored.data)),
            crc32c=self.crc32c_override.get(str(path), crc32c_b64(stored.data)),
        )

    async def list_objects(self, prefix: ObjectPath) -> tuple[StoredObject, ...]:
        return tuple(
            self._stored(ObjectPath(bucket=prefix.bucket, name=key.split("/", 3)[3]))
            for key in self.objects
            if key.startswith(str(prefix) + "/")
        )

    async def stat(self, path: ObjectPath) -> StoredObject | None:
        return self._stored(path) if str(path) in self.objects else None

    async def create(
        self, path: ObjectPath, data: bytes, *, content_type: str
    ) -> StoredObject | None:
        other = self.appears_before_create.pop(str(path), None)
        if other is not None:
            self.put(path, other)
        if str(path) in self.objects:
            return None
        self.put(path, data)
        self.content_types[str(path)] = content_type
        return self._stored(path)

    async def create_from_stream(
        self, path: ObjectPath, body: CheckedStream, *, content_type: str
    ) -> StoredObject | None:
        received = bytearray()
        async with aclosing(body.chunks) as chunks:
            if str(path) in self.objects:
                return None
            async for chunk in chunks:
                received += chunk
        if not body.completed or len(received) != body.size:
            raise IncompleteTransfer("the body ended before its checks completed")
        other = self.appears_during_upload.pop(str(path), None)
        if other is not None:
            self.put(path, other)
            return None
        # As GCS's ifGenerationMatch=0 at finalize: another upload may have finished meanwhile.
        if str(path) in self.objects:
            return None
        self.put(path, bytes(received))
        self.content_types[str(path)] = content_type
        return self._stored(path)

    async def replace_file(
        self, path: ObjectPath, file: Path, *, content_type: str
    ) -> StoredObject:
        self.put(path, await asyncio.to_thread(file.read_bytes))
        self.content_types[str(path)] = content_type
        return self._stored(path)

    async def delete(self, path: ObjectPath, generation: int) -> bool:
        stored = self.objects.get(str(path))
        if stored is None or stored.generation != generation:
            return False
        self.remove(path)
        return True

    async def open_read(self, ref: ObjectRef) -> ByteStream:
        stored = self.objects.get(str(ref.path))
        if stored is None or stored.generation != ref.generation:
            raise ObjectChanged(f"{ref.path} no longer has generation {ref.generation}")
        self.reads.append(str(ref.path))
        return ByteStream(expected_size=len(stored.data), chunks=self._chunks(ref, stored.data))

    async def _chunks(self, ref: ObjectRef, data: bytes) -> AsyncGenerator[bytes, None]:
        for start in range(0, len(data), STEP):
            yield data[start : start + STEP]
        current = self.objects.get(str(ref.path))
        if current is None or current.generation != ref.generation:
            raise ObjectChanged(f"{ref.path} changed generation while it was read")


class FakeTables:
    """ClickHouse as the loader sees it, counting rows per object.

    A ``staged`` table loads into a staging copy, which holds ``staging_rows`` of
    ``staging_release`` under ``staging_uuid`` until it is swapped in.
    """

    def __init__(self, store: FakeStore, archive: dict[str, str] | None = None) -> None:
        self.store = store
        self.archive = archive or {}
        self.uuid = UUID(int=1)
        self.updates: UpdateMode = "diffs"
        self.load_sql = "0" * 64
        self.rows: dict[str, int] = {}
        self.records: dict[tuple[str, str], LoadRecord] = {}
        self.loads: list[str] = []
        self.operations: list[Operation] = []
        self.failures: list[IngestionError] = []
        self.short_by = 0
        self.collapsed = 0
        self.found = Duplicates(identical_rows=0, conflicting_keys=0, examples=())
        self.scanned: list[str] = []
        self.flagged = 0
        self.broken = 0
        self.marked: list[str] = []
        self.keys: set[str] = set()
        self.staged = False
        self.staging_uuid: UUID | None = None
        self.staging_release: str | None = None
        self.staging_rows: dict[str, int] = {}
        self.copies = 0
        self.swaps = 0

    async def table(self, dataset: str) -> TableState:
        return TableState(
            name=dataset,
            into=dataset,
            staged=self.staged,
            dataset=dataset,
            archive=self.archive.get(dataset, dataset),
            uuid=self.uuid,
            has_rows=bool(self.rows),
            load_sql_sha256=self.load_sql,
            delete_sql_sha256="1" * 64,
            updates=self.updates,
        )

    async def receipts(
        self, table: TableState, release: str, *, prefix: str
    ) -> dict[str, LoadRecord]:
        return {
            record.source_object: record
            for record in self.records.values()
            if record.target == table.name and record.source_release == release
        }

    async def stage(self, table: TableState, release: str) -> TableState:
        if self.staging_uuid is None or self.staging_release != release:
            self.copies += 1
            self.staging_uuid = UUID(int=100 + self.copies)
            self.staging_release, self.staging_rows = release, {}
        return table.model_copy(
            update={
                "into": f"{table.name}_staging",
                "uuid": self.staging_uuid,
                "has_rows": bool(self.staging_rows),
            }
        )

    async def swap(self, table: TableState) -> None:
        if table.into != table.name:
            assert self.staging_uuid == table.uuid
            self.uuid, self.rows = table.uuid, self.staging_rows
        self.swaps += 1
        self.staging_uuid, self.staging_release, self.staging_rows = None, None, {}

    async def drop_leftover(self, table: TableState, held: str) -> None:
        if self.staging_release is None or self.staging_release <= held:
            self.staging_uuid, self.staging_release, self.staging_rows = None, None, {}

    def _into(self, table: str) -> dict[str, int]:
        return self.staging_rows if table.endswith("_staging") else self.rows

    async def loaded(self, dataset: str, source_object: ObjectPath) -> LoadRecord | None:
        self.keys.add(dataset)
        return self.records.get((dataset, str(source_object)))

    async def load(self, request: LoadObject) -> int:
        self.keys.add(request.dataset)
        path = request.object_ref.path
        self.loads.append(path.name.rsplit("/", 1)[-1])
        self.operations.append(request.operation)
        if self.failures:
            raise self.failures.pop(0)
        data = self.store.data(path)
        if path.name.endswith(".parquet"):
            rows = pq.read_metadata(pa.BufferReader(data)).num_rows  # pyright: ignore[reportUnknownMemberType]
        else:
            rows = gzip.decompress(data).count(b"\n")
        into = self._into(request.into)
        into[f"{request.dataset}:{path}"] = rows - self.short_by
        return into[f"{request.dataset}:{path}"]

    async def record(self, record: LoadRecord) -> None:
        self.records[(record.target, record.source_object)] = record

    async def live_rows(self, table: TableState, release: str) -> int:
        self.keys.add(table.dataset)
        found = self._into(table.into).items()
        return sum(count for key, count in found if key.startswith(f"{table.dataset}:")) - (
            self.collapsed
        )

    async def broken_indexes(self, table: TableState, release: str) -> int:
        return self.broken

    async def duplicates(self, dataset: str, objects: Sequence[ObjectPath]) -> Duplicates:
        self.keys.add(dataset)
        self.scanned = [path.name.rsplit("/", 1)[-1] for path in objects]
        return self.found

    async def mark_removed(self, dataset: str, release: str) -> int:
        self.marked.append(release)
        return self.flagged


class FakeApplied:
    """The ``applied`` table, newest record last."""

    def __init__(self) -> None:
        self.records: list[AppliedRelease] = []

    async def record(self, applied: AppliedRelease) -> None:
        self.records.append(applied)

    async def took(self, target: str, target_uuid: UUID, release: ReleaseId) -> bool:
        return any(
            record.target == target
            and record.target_uuid == target_uuid
            and record.release == release
            for record in self.records
        )

    async def rebased(
        self, target: str, target_uuid: UUID, after: ReleaseId, through: ReleaseId
    ) -> bool:
        return any(
            record.target == target
            and record.target_uuid == target_uuid
            and record.from_release is None
            and after < record.release <= through
            for record in self.records
        )

    async def latest(self, target: str, target_uuid: UUID | None = None) -> AppliedRelease | None:
        return next(
            (
                found
                for found in reversed(self.records)
                if found.target == target and target_uuid in (None, found.target_uuid)
            ),
            None,
        )


class FakeJobs:
    """Archives a job's shards in this process, failing each shard in ``failing`` once."""

    def __init__(self, service: DownloadDatasetService, failing: set[int]) -> None:
        self.service = service
        self.failing = failing
        self.submitted: list[tuple[int, ...]] = []
        self.jobs: list[ShardJob] = []
        self.parts: list[str | None] = []
        self.outcomes: dict[str, JobOutcome] = {}
        self.left: dict[str, bool] = {}
        self.deleted: list[str] = []
        self.waited: list[str] = []
        self.converts: list[ConvertJob] = []

    async def running(self, family: ArchiveFamily = ArchiveFamily.CORE) -> dict[str, bool]:
        self.family = family
        left, self.left = self.left, {}
        return left

    async def delete(self, name: str) -> None:
        self.deleted.append(name)

    async def submit(self, job: ShardJob) -> str:
        self.jobs.append(job)
        self.submitted.append(job.shards)
        self.parts.append(job.part)
        outcome = JobOutcome.SUCCEEDED
        for index in job.shards:
            if index in self.failing:
                self.failing.discard(index)
                outcome = JobOutcome.FAILED
                continue
            await self.service.archive_shard_at(
                DownloadShard(
                    release=job.release_id,
                    dataset=job.dataset,
                    shard=index,
                    bucket=job.bucket,
                    prefix=job.prefix,
                    from_release=job.from_release,
                    part=job.part,
                )
            )
        name = f"job-{len(self.submitted)}"
        self.outcomes[name] = outcome
        return name

    async def submit_convert(self, job: ConvertJob) -> str:
        self.converts.append(job)
        name = f"convert-{len(self.converts)}"
        self.outcomes[name] = JobOutcome.SUCCEEDED
        return name

    async def wait(self, name: str) -> JobOutcome:
        self.waited.append(name)
        return self.outcomes[name]


class FakeSearchSource:
    """The two tables as the search source reads them: joined rows for a base or a diff."""

    def __init__(self) -> None:
        self.base_rows: list[SourceRows] = []
        self.diff_rows: list[SourceRows] = []
        self.asked: list[tuple[str | None, str, int, int]] = []
        self.bounded: list[str] = []
        """The releases whose bounds were read, once per read."""

    async def bounds(self, release: str) -> tuple[int, int]:
        self.bounded.append(release)
        keys = [rows.corpusid for rows in (*self.base_rows, *self.diff_rows)] or [0]
        return min(keys), max(keys)

    async def base(self, release: str, low: int, high: int) -> AsyncGenerator[SourceRows]:
        self.asked.append((None, release, low, high))
        return self._stream(self.base_rows)

    async def diff(
        self, from_release: str, release: str, low: int, high: int
    ) -> AsyncGenerator[SourceRows]:
        self.asked.append((from_release, release, low, high))
        return self._stream(self.diff_rows)

    async def _stream(self, rows: list[SourceRows]) -> AsyncGenerator[SourceRows]:
        for row in rows:
            yield row


class FakeSearchSink:
    """An index per name, keeping each id's latest version and its source, or None once deleted."""

    target: str | None = None

    async def alias_target(self, alias: str) -> str | None:
        return self.target

    async def switch_alias(self, alias: str, index: str) -> None:
        self.target = index

    def __init__(self) -> None:
        self.indices: dict[str, dict[str, tuple[int, dict[str, Any] | None]]] = {}
        self.created: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {}
        self.requests: list[tuple[str, int]] = []
        self.refreshed: list[str] = []
        self.intervals: dict[str, str | None] = {}
        """Each index's refresh interval, once set."""
        self.refused: str | None = None
        """A corpus ID whose item every bulk request refuses."""

    async def exists(self, index: str) -> bool:
        return index in self.indices

    async def create_index(
        self, index: str, mapping: Mapping[str, Any], settings: Mapping[str, Any]
    ) -> None:
        self.indices[index] = {}
        self.created[index] = (dict(mapping), dict(settings))

    async def bulk(self, index: str, operations: Sequence[BulkOperation]) -> None:
        self.requests.append((index, len(operations)))
        documents = self.indices.setdefault(index, {})
        for operation in operations:
            current = documents.get(operation.id)
            if operation.id == self.refused or (current and operation.version < current[0]):
                raise BulkRefused(
                    f"{index}: 1 of {len(operations)} bulk items refused; "
                    f"corpusid {operation.id}: version_conflict_engine_exception"
                )
            source = None if isinstance(operation, DeleteDocument) else operation.document.source()
            documents[operation.id] = (operation.version, source)

    async def set_refresh_interval(self, index: str, interval: str | None) -> None:
        self.intervals[index] = interval

    async def refresh(self, index: str) -> None:
        self.refreshed.append(index)


def paper_row(corpusid: int, version: int, **values: Any) -> PaperRow:  # noqa: ANN401
    """A live ``papers`` row at ``version`` with ``values`` over the defaults."""
    return PaperRow.model_validate(
        {
            "corpusid": corpusid,
            "version": version,
            "source_release": RELEASE,
            "is_deleted": False,
            **values,
        }
    )


def abstract_row(corpusid: int, version: int) -> AbstractRow:
    return AbstractRow(corpusid=corpusid, version=version, source_release=RELEASE, is_deleted=False)


def best_row(
    corpusid: int,
    text: str = "A synthetic abstract.",
    source: Literal["s2", "openalex"] = "s2",
    work_id: int | None = None,
) -> BestAbstractRow:
    return BestAbstractRow(corpusid=corpusid, abstract=text, source=source, work_id=work_id)


def search_document(paper: PaperRow) -> BulkOperation:
    """The write the core builds for ``paper`` at contract version 1."""
    operation = document_operation(SourceRows(corpusid=paper.corpusid, paper=paper), 1)
    assert operation is not None
    return operation
