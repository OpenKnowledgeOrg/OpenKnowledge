"""Ports for duplicate input export, detection, and version-aware citation traversal."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Literal, Protocol

from openknowledge_contracts.manifests import ObjectPath
from openknowledge_core.duplicates.commands import DetectResult
from openknowledge_core.duplicates.models import (
    DetectJob,
    DetectOptions,
    ExportDataset,
    KeyRange,
    PublishedTable,
    PublishPlan,
)
from openknowledge_core.duplicates.projection import Citation, CitationSnapshot, Groups
from openknowledge_core.ingestion.models import JobOutcome
from openknowledge_core.ingestion.ports import ExportGuardSource, PartStore


class ExportSource(ExportGuardSource, Protocol):
    async def key_bounds(self, dataset: ExportDataset) -> tuple[int, int] | None:
        """The lowest and highest key stored for the dataset, or None if it has no rows."""
        ...

    async def export(self, dataset: ExportDataset, keys: KeyRange, file: Path) -> None:
        """Write the dataset's live rows with keys in ``keys`` to ``file`` as one Parquet file."""
        ...


class ExportStore(PartStore, Protocol):
    async def delete(self, path: ObjectPath, generation: int) -> bool:
        """Delete that generation of the object; False if it is gone or was replaced."""
        ...


class DuplicateDetector(Protocol):
    """Run local DuckDB duplicate detection on a verified input directory."""

    async def detect(self, options: DetectOptions) -> DetectResult: ...


class DetectJobs(Protocol):
    """Submit and inspect Cloud Batch duplicate-detection jobs."""

    async def submit_detect(self, job: DetectJob) -> str: ...

    async def active_detect_jobs(self, export_id: str) -> list[str]: ...

    async def wait(self, name: str) -> JobOutcome: ...


class DuplicatePublishPort(Protocol):
    """Stage, verify, and atomically swap duplicate-detection tables into ClickHouse."""

    async def publish(self, plan: PublishPlan) -> tuple[PublishedTable, ...]: ...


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


class MembershipSource(Protocol):
    async def groups(self, ids: tuple[int, ...], *, raw_limit: int) -> Groups:
        """Read all aliases and versions of the requested listings from one verified build."""
        ...
