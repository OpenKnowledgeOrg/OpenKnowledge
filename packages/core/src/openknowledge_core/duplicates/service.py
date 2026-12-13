"""Export the live rows duplicate detection reads, so it runs on Batch and not on ClickHouse."""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from datetime import datetime
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

from openknowledge_contracts.manifests import ObjectPath, Producer
from openknowledge_core.duplicates.commands import ExportDuplicateInputs, ExportResult
from openknowledge_core.duplicates.errors import ExportRefused
from openknowledge_core.duplicates.models import (
    BUILT_FROM_PAPERS,
    DATASETS,
    RELEASE_TARGETS,
    ExportDataset,
    ExportFile,
    ExportManifest,
    key_ranges,
)
from openknowledge_core.duplicates.ports import ExportSource, ExportStore
from openknowledge_core.ingestion.errors import ArchiveConflict
from openknowledge_core.ingestion.exports import ExportGuard, export_part, retried
from openknowledge_core.ingestion.ports import AppliedReleases
from openknowledge_core.ingestion.service import read_small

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
        retry_delays: Sequence[float] = (30.0, 120.0),
    ) -> None:
        self._store = store
        self._source = source
        self._guard = ExportGuard(source, applied, RELEASE_TARGETS)
        self._producer = producer
        self._clock = clock
        self._retry_delays = retry_delays

    async def export(self, command: ExportDuplicateInputs) -> ExportResult:
        """Write every part, then the manifest; a rerun of an unfinished export rewrites all.

        A finished export, one with a manifest, is never touched again. The manifest is
        written only if no table was swapped or written and no write ran at either end.
        """
        manifest_path = command.path("manifest.json")
        if await self._store.stat(manifest_path) is not None:
            raise ArchiveConflict(f"{manifest_path} exists; export under another id")
        started = self._clock()
        state = await self._guard.start()
        releases = state.releases
        files = {dataset.name: await self._dataset(command, dataset) for dataset in DATASETS}
        await self._guard.finish(state)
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
        await retried(lambda: self._create(manifest_path, data), self._retry_delays)
        return ExportResult(manifest=manifest_path, rows=manifest.rows)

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
                part = await export_part(
                    partial(self._source.export, dataset, keys),
                    self._store,
                    command.path(name),
                    file,
                    name=name,
                    retry_delays=self._retry_delays,
                )
                files.append(
                    ExportFile(
                        name=name,
                        rows=part.rows,
                        size=part.stored.size,
                        crc32c=part.stored.crc32c,
                        generation=part.stored.ref.generation,
                        key_start=keys.start,
                        key_stop=keys.stop,
                    )
                )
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
