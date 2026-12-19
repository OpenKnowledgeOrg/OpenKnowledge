"""Ports for duplicate input export and version-aware citation traversal."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Literal, Protocol

from openknowledge_core.duplicates.models import ExportDataset, KeyRange
from openknowledge_core.duplicates.projection import Citation, CitationSnapshot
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


type Direction = Literal["out", "in", "both"]


class CitationSource(Protocol):
    """Read one frozen release. Return all matching rows up to the limit, or raise."""

    async def snapshot(self) -> CitationSnapshot:
        """Return the live source and both edge tables or refuse an incomplete build."""
        ...

    async def neighbours(
        self, ids: tuple[int, ...], direction: Direction, limit: int
    ) -> Sequence[int]:
        """Distinct raw neighbours of any listing in ids."""
        ...

    async def induced(self, ids: tuple[int, ...], limit: int) -> Sequence[Citation]:
        """All directed citations between listings in ids, including original citation IDs."""
        ...
