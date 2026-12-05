"""Export the live rows duplicate detection reads, so it runs on Batch and not on ClickHouse."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow.parquet as pq

from openknowledge_contracts.datasets import ReleaseId
from openknowledge_contracts.manifests import Producer
from openknowledge_core.duplicates.commands import ExportDuplicateInputs, ExportResult
from openknowledge_core.duplicates.errors import ExportRefused
from openknowledge_core.duplicates.models import (
    DATASETS,
    PARQUET,
    RELEASE_TARGETS,
    ExportDataset,
    ExportFile,
    ExportManifest,
    key_ranges,
)
from openknowledge_core.duplicates.ports import ExportSource, ExportStore
from openknowledge_core.ingestion.errors import ArchiveConflict, ParquetInvalid
from openknowledge_core.ingestion.ports import AppliedReleases

log = logging.getLogger(__name__)


class DuplicateInputExport:
    def __init__(
        self,
        *,
        store: ExportStore,
        source: ExportSource,
        applied: AppliedReleases,
        producer: Producer,
        clock: Callable[[], datetime],
    ) -> None:
        self._store = store
        self._source = source
        self._applied = applied
        self._producer = producer
        self._clock = clock

    async def export(self, command: ExportDuplicateInputs) -> ExportResult:
        """Write every part, then the manifest; a rerun of an unfinished export rewrites all.

        A finished export, one with a manifest, is never touched again.
        """
        manifest_path = command.path("manifest.json")
        if await self._store.stat(manifest_path) is not None:
            raise ArchiveConflict(f"{manifest_path} exists; export under another id")
        started = self._clock()
        releases = await self._releases()
        files = {dataset.name: await self._dataset(command, dataset) for dataset in DATASETS}
        manifest = ExportManifest(
            export_id=command.export_id,
            started_at=started,
            finished_at=self._clock(),
            producer=self._producer,
            releases=releases,
            rows={name: sum(file.rows for file in parts) for name, parts in files.items()},
            files=files,
        )
        data = manifest.model_dump_json(indent=2).encode()
        if await self._store.create(manifest_path, data, content_type="application/json") is None:
            raise ArchiveConflict(f"{manifest_path} appeared during the export; check both runs")
        return ExportResult(manifest=manifest_path, rows=manifest.rows)

    async def _releases(self) -> dict[str, ReleaseId]:
        """The release each table holds, as read-table builds tell it.

        A receipt counts only while it names the live table, so a staged load that recorded
        its release and then failed before the swap is not taken for the table's contents.
        """
        live = await self._source.table_uuids()
        releases: dict[str, ReleaseId] = {}
        for target in RELEASE_TARGETS:
            found = await self._applied.latest(target)
            if found is not None and found.target_uuid == live.get(target.partition("@")[0]):
                releases[target] = found.release
        return releases

    async def _dataset(
        self, command: ExportDuplicateInputs, dataset: ExportDataset
    ) -> tuple[ExportFile, ...]:
        bounds = await self._source.key_bounds(dataset)
        if bounds is None:
            raise ExportRefused(f"{dataset.name} has no rows; nothing to detect duplicates in")
        files: list[ExportFile] = []
        with TemporaryDirectory() as scratch:
            file = Path(scratch) / "part.parquet"
            for number, keys in enumerate(key_ranges(*bounds, dataset.parts)):
                name = f"{dataset.name}/part-{number:05d}.parquet"
                path = command.path(name)
                await self._source.export(dataset, keys, file)
                rows = await asyncio.to_thread(_rows, file, name)
                stored = await self._store.replace_file(path, file, content_type=PARQUET)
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
                log.info("exported %s: %d rows", path, rows)
        if not any(file.rows for file in files):
            raise ExportRefused(f"{dataset.name} exported no rows; nothing to detect duplicates in")
        return tuple(files)


def _rows(file: Path, name: str) -> int:
    """The rows of a whole Parquet file; a query that broke off leaves no footer to read."""
    try:
        return pq.read_metadata(file).num_rows  # pyright: ignore[reportUnknownMemberType]
    except (OSError, ValueError):
        raise ParquetInvalid(f"{name} is not a whole Parquet file; rerun the export") from None
