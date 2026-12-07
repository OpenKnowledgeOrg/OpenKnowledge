"""Ports the duplicate input export needs."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

from openknowledge_contracts.datasets import ReleaseId
from openknowledge_contracts.manifests import ObjectPath
from openknowledge_core.duplicates.models import ExportDataset, KeyRange, LiveTable
from openknowledge_core.ingestion.models import StoredObject
from openknowledge_core.ingestion.ports import ArtifactStore


class ExportSource(Protocol):
    async def live_tables(self) -> dict[str, LiveTable]:
        """Each table the export reads, by name; a swap changes its UUID, a write its block."""
        ...

    async def running_writes(self) -> list[str]:
        """Running write query IDs and unfinished mutations in the database."""
        ...

    async def newest_papers_release(self) -> ReleaseId | None:
        """The newest ``source_release`` stored in ``papers``, deletion tombstones included."""
        ...

    async def pending_deltas(self) -> list[str]:
        """Kept read-table delta tables still present from an unfinished in-place update."""
        ...

    async def key_bounds(self, dataset: ExportDataset) -> tuple[int, int] | None:
        """The lowest and highest key stored for the dataset, or None if it has no rows."""
        ...

    async def export(self, dataset: ExportDataset, keys: KeyRange, file: Path) -> None:
        """Write the dataset's live rows with keys in ``keys`` to ``file`` as one Parquet file."""
        ...


class ExportStore(ArtifactStore, Protocol):
    async def replace_file(
        self, path: ObjectPath, file: Path, *, content_type: str
    ) -> StoredObject:
        """Upload a local file, replacing any object at ``path``."""
        ...
