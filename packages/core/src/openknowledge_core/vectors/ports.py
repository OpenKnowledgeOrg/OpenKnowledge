"""Narrow, backend-agnostic ports for vector indexing, Batch orchestration, snapshots, retrieval.

Backend-specific mechanics (Qdrant quantization schemas, HNSW thresholds, payload index DDL,
optimizer polling, alias payloads) stay strictly inside the adapter package. Query retrieval
reuses the existing ``VectorSearch`` port from ``openknowledge_core.embedding_runs.ports``.
"""

from __future__ import annotations

from collections.abc import AsyncGenerator, Sequence
from pathlib import Path
from typing import Protocol

from openknowledge_contracts.vectors import VectorContract
from openknowledge_core.embedding_runs.models import JobSummary, RunConfig
from openknowledge_core.embedding_runs.ports import VectorSearch
from openknowledge_core.vectors.commands import VectorLoadJob
from openknowledge_core.vectors.models import (
    CollectionName,
    GenerationInspection,
    SnapshotDescription,
    VectorGenerationManifest,
    VectorPoint,
    VectorRow,
    VectorShardReceipt,
)
from openknowledge_core.vectors.progress import VectorIndexed, VectorState


class VectorSource(Protocol):
    """Streaming row source (used for local/ClickHouse reads and tests)."""

    async def bounds(self, run: str) -> tuple[int, int]:
        """Smallest and largest corpus ID in ``paper_vectors`` for ``run``."""
        ...

    async def base(self, run: str, low: int, high: int) -> AsyncGenerator[VectorRow]:
        """Stream live papers and their latest ``run`` vectors in ``[low, high]``."""
        ...


class VectorMetadataExporter(Protocol):
    """Short ClickHouse read exporting paper payload metadata to Parquet."""

    async def export_metadata(
        self,
        *,
        low: int,
        high: int,
        file: Path,
        include_live_abstract: bool = False,
        expected: VectorGenerationManifest | None = None,
    ) -> None:
        """Write live papers metadata in ``[low, high]`` to ``file`` as Parquet."""
        ...


class VectorShardReader(Protocol):
    """Read pinned GCS ``fp16`` shards, generation manifests, metadata, mean, and shard receipts."""

    async def read_shard_bytes(
        self,
        bucket: str,
        run: str,
        shard: int,
        *,
        expected_generation: int | None = None,
    ) -> tuple[bytes, int]:
        """Return ``(parquet_bytes, gcs_generation)`` pinned to ``expected_generation`` when set."""
        ...

    async def read_metadata_parquet(self, bucket: str, prefix: str, shard: int) -> bytes:
        """Return exported metadata Parquet bytes for ``shard``."""
        ...

    async def metadata_exists(self, bucket: str, prefix: str, shard: int) -> bool:
        """Whether exported metadata Parquet for ``shard`` exists in GCS."""
        ...

    async def read_bytes(self, bucket: str, name: str) -> bytes:
        """Read raw bytes (e.g. corpus mean ``.npy`` or validation report JSON) from GCS."""
        ...

    async def write_generation_manifest(
        self, bucket: str, artifacts_prefix: str, manifest: VectorGenerationManifest
    ) -> None: ...

    async def read_generation_manifest(
        self, bucket: str, artifacts_prefix: str, generation_id: str
    ) -> VectorGenerationManifest: ...

    async def write_shard_receipt(
        self, bucket: str, artifacts_prefix: str, receipt: VectorShardReceipt
    ) -> None: ...

    async def read_shard_receipt(
        self, bucket: str, artifacts_prefix: str, generation_id: str, shard: int
    ) -> VectorShardReceipt | None: ...

    async def run_config(self, run: str) -> RunConfig: ...


class VectorSink(Protocol):
    """Narrow backend-agnostic write/lifecycle port for immutable collection generations."""

    async def prepare_generation(
        self, collection: CollectionName, contract: VectorContract
    ) -> bool:
        """Idempotently prepare ``collection`` (schema + payload indexes before bulk load)."""
        ...

    async def write_batch(self, collection: CollectionName, points: Sequence[VectorPoint]) -> None:
        """Durably write one bounded batch of unit vectors and payloads."""
        ...

    async def finalize(
        self,
        collection: CollectionName,
        contract: VectorContract,
        *,
        expected_points: int | None = None,
        probe_vector: Sequence[float] | None = None,
        poll_interval_seconds: float = 5.0,
        wait_timeout_seconds: float = 3600.0,
    ) -> GenerationInspection:
        """Enable indexing, wait for backend optimization & health, verify counts and probe."""
        ...

    async def inspect(
        self, collection: CollectionName, contract: VectorContract
    ) -> GenerationInspection | None:
        """Return observed health, counts, config/index parity, and alias target, or None."""
        ...

    async def publish(self, alias: CollectionName, collection: CollectionName) -> None:
        """Atomically point ``alias`` at ``collection``."""
        ...


class VectorSnapshotStore(Protocol):
    """Optional snapshot port kept separate from core indexing."""

    async def create_snapshot(self, collection: CollectionName) -> SnapshotDescription: ...


class VectorBatchJobs(Protocol):
    """Cloud Batch job submission and inspection for sharded vector loading."""

    async def submit_vector_load(self, job: VectorLoadJob) -> str:
        """Submit one Batch job covering ``job.shards`` and return its job name."""
        ...

    async def active_vector_jobs(self, collection: CollectionName) -> list[str]:
        """Active Batch jobs currently targeting ``collection``."""
        ...

    async def describe(self, name: str) -> JobSummary: ...


class VectorIndexedProgress(Protocol):
    async def state(self, embedding_run: str) -> VectorState: ...

    async def receipts(self) -> list[VectorIndexed]: ...

    async def record(self, receipt: VectorIndexed) -> None: ...


__all__ = [
    "VectorBatchJobs",
    "VectorIndexedProgress",
    "VectorMetadataExporter",
    "VectorSearch",
    "VectorShardReader",
    "VectorSink",
    "VectorSnapshotStore",
    "VectorSource",
]
