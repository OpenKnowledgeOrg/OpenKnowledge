"""Export the live rows duplicate detection reads, so it runs on Batch and not on ClickHouse."""

from __future__ import annotations

import asyncio
import logging
import shutil
from collections.abc import Awaitable, Callable, Sequence
from datetime import datetime
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow.compute as pc
import pyarrow.parquet as pq

from openknowledge_contracts.datasets import ReleaseId
from openknowledge_contracts.manifests import ObjectPath, Producer
from openknowledge_core.duplicates.commands import ExportDuplicateInputs, ExportResult
from openknowledge_core.duplicates.errors import ExportRefused
from openknowledge_core.duplicates.models import (
    BUILT_FROM_PAPERS,
    DATASETS,
    PARQUET,
    RELEASE_TARGETS,
    ExportDataset,
    ExportFile,
    ExportManifest,
    LiveTable,
    key_ranges,
)
from openknowledge_core.duplicates.ports import ExportSource, ExportStore
from openknowledge_core.ingestion.errors import ArchiveConflict, ParquetInvalid, TransientError
from openknowledge_core.ingestion.ports import AppliedReleases
from openknowledge_core.ingestion.service import read_small

log = logging.getLogger(__name__)

# Free disk a part may fill; the largest, of papers, is about 0.5 GB.
MIN_FREE_BYTES = 2_000_000_000


class DuplicateInputExport:
    def __init__(
        self,
        *,
        store: ExportStore,
        source: ExportSource,
        applied: AppliedReleases,
        producer: Producer,
        clock: Callable[[], datetime],
        retry_delays: Sequence[float] = (30.0, 120.0),
    ) -> None:
        self._store = store
        self._source = source
        self._applied = applied
        self._producer = producer
        self._clock = clock
        self._retry_delays = retry_delays
        self._newest_papers: str | None = None

    async def export(self, command: ExportDuplicateInputs) -> ExportResult:
        """Write every part, then the manifest; a rerun of an unfinished export rewrites all.

        A finished export, one with a manifest, is never touched again. The manifest is
        written only if no table was swapped or written and no write ran at either end.
        """
        manifest_path = command.path("manifest.json")
        if await self._store.stat(manifest_path) is not None:
            raise ArchiveConflict(f"{manifest_path} exists; export under another id")
        started = self._clock()
        await self._refuse_writes("start")
        live = await self._source.live_tables()
        releases = await self._releases(live)
        files = {dataset.name: await self._dataset(command, dataset) for dataset in DATASETS}
        await self._refuse_writes("end")
        await self._refuse_changes(live, releases)
        # An in-place diff that failed midway leaves newer rows under the older receipt.
        if self._newest_papers is not None and self._newest_papers > releases["papers"]:
            raise ExportRefused(
                f"papers holds rows of {self._newest_papers} past its applied release "
                f"{releases['papers']}; finish or roll back that load first"
            )
        behind = tuple(t for t in BUILT_FROM_PAPERS if releases[t] < releases["papers"])
        if behind:
            log.warning("%s built from a papers release older than %s", behind, releases["papers"])
        manifest = ExportManifest(
            export_id=command.export_id,
            started_at=started,
            finished_at=self._clock(),
            producer=self._producer,
            releases=releases,
            behind_papers=behind,
            rows={name: sum(file.rows for file in parts) for name, parts in files.items()},
            files=files,
        )
        data = manifest.model_dump_json(indent=2).encode()
        await self._retried(lambda: self._create(manifest_path, data))
        return ExportResult(manifest=manifest_path, rows=manifest.rows)

    async def _releases(self, live: dict[str, LiveTable]) -> dict[str, ReleaseId]:
        """The release each table holds, from the newest receipt that names its live UUID.

        A staged load that recorded its release and then failed before the swap names
        another UUID, so it is not taken for the table's contents.
        """
        releases: dict[str, ReleaseId] = {}
        for target in RELEASE_TARGETS:
            table = live.get(target.partition("@")[0])
            found = None if table is None else await self._applied.latest(target, table.uuid)
            if found is None:
                raise ExportRefused(f"no applied release names the live {target}")
            releases[target] = found.release
        return releases

    async def _refuse_writes(self, when: str) -> None:
        running = await self._source.running_writes()
        if running:
            raise ExportRefused(f"writes ran at the export's {when}: {', '.join(running)}; rerun")

    async def _refuse_changes(
        self, live: dict[str, LiveTable], releases: dict[str, ReleaseId]
    ) -> None:
        now = await self._source.live_tables()
        changed = [
            name
            for name, table in live.items()
            if name not in now or now[name].uuid != table.uuid or now[name].block > table.block
        ]
        if changed or await self._releases(now) != releases:
            raise ExportRefused(f"{changed or 'applied'} changed during the export; rerun it")

    async def _dataset(
        self, command: ExportDuplicateInputs, dataset: ExportDataset
    ) -> tuple[ExportFile, ...]:
        bounds = await self._source.key_bounds(dataset)
        if bounds is None:
            raise ExportRefused(f"{dataset.name} has no rows; nothing to detect duplicates in")
        files: list[ExportFile] = []
        if dataset.name == "papers":
            self._newest_papers = None
        with TemporaryDirectory() as scratch:
            file = Path(scratch) / "part.parquet"
            for number, keys in enumerate(key_ranges(*bounds, dataset.parts)):
                name = f"{dataset.name}/part-{number:05d}.parquet"
                path = command.path(name)
                if shutil.disk_usage(scratch).free < MIN_FREE_BYTES:
                    raise ExportRefused(f"less than {MIN_FREE_BYTES} bytes free for {name}")
                await self._retried(partial(self._source.export, dataset, keys, file))
                rows = await asyncio.to_thread(_rows, file, name)
                if dataset.name == "papers" and rows:
                    newest = await asyncio.to_thread(_newest_release, file)
                    if self._newest_papers is None or newest > self._newest_papers:
                        self._newest_papers = newest
                upload = partial(self._store.replace_file, path, file, content_type=PARQUET)
                stored = await self._retried(upload)
                file.unlink()
                files.append(
                    ExportFile(
                        name=name,
                        rows=rows,
                        size=stored.size,
                        crc32c=stored.crc32c,
                        generation=stored.ref.generation,
                        key_start=keys.start,
                        key_stop=keys.stop,
                    )
                )
                log.info("exported %s: %d rows, %d bytes", path, rows, stored.size)
        if not any(file.rows for file in files):
            raise ExportRefused(f"{dataset.name} exported no rows; nothing to detect duplicates in")
        return tuple(files)

    async def _create(self, path: ObjectPath, data: bytes) -> None:
        """Create the manifest; one already there counts only if a lost answer wrote it."""
        if await self._store.create(path, data, content_type="application/json") is not None:
            return
        existing = await self._store.stat(path)
        if existing is None or await read_small(self._store, existing, len(data)) != data:
            raise ArchiveConflict(f"{path} appeared during the export; check both runs")

    async def _retried[T](self, call: Callable[[], Awaitable[T]]) -> T:
        """``call`` again after each transient failure, as often as there are delays."""
        for delay in self._retry_delays:
            try:
                return await call()
            except TransientError as exc:
                log.warning("%s; retrying in %.0f s", exc, delay)
                await asyncio.sleep(delay)
        return await call()


def _rows(file: Path, name: str) -> int:
    """The rows of a whole Parquet file; a query that broke off leaves no footer to read."""
    try:
        return pq.read_metadata(file).num_rows  # pyright: ignore[reportUnknownMemberType]
    except (OSError, ValueError):
        raise ParquetInvalid(f"{name} is not a whole Parquet file; rerun the export") from None


def _newest_release(file: Path) -> str:
    """The newest ``source_release`` among a part's papers, as an ISO date."""
    column = pq.read_table(file, columns=["source_release"])["source_release"]  # pyright: ignore[reportUnknownMemberType]
    return pc.max(column).as_py().isoformat()  # pyright: ignore[reportUnknownMemberType, reportAttributeAccessIssue]
