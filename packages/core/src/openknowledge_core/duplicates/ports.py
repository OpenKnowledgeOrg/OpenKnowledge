"""Ports the duplicate input export needs."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

from openknowledge_core.duplicates.models import ExportDataset, KeyRange
from openknowledge_core.ingestion.ports import ExportGuardSource, PartStore


class ExportSource(ExportGuardSource, Protocol):
    async def key_bounds(self, dataset: ExportDataset) -> tuple[int, int] | None:
        """The lowest and highest key stored for the dataset, or None if it has no rows."""
        ...

    async def export(self, dataset: ExportDataset, keys: KeyRange, file: Path) -> None:
        """Write the dataset's live rows with keys in ``keys`` to ``file`` as one Parquet file."""
        ...


class ExportStore(PartStore, Protocol):
    pass
