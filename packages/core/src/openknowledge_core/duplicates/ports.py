"""Ports the duplicate input export needs."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol
from uuid import UUID

from openknowledge_contracts.manifests import ObjectPath
from openknowledge_core.duplicates.models import ExportDataset, KeyRange
from openknowledge_core.ingestion.models import StoredObject
from openknowledge_core.ingestion.ports import ArtifactStore


class ExportSource(Protocol):
    async def table_uuids(self) -> dict[str, UUID]:
        """The live UUID of each table the export reads, which a receipt must name to count."""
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
