"""Ports embedding runs need."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

import numpy as np
import numpy.typing as npt

from openknowledge_contracts.manifests import ObjectPath
from openknowledge_core.embedding_runs.models import (
    DiskSpace,
    EmbeddingBatch,
    EmbedJob,
    GpuStats,
    JobSummary,
    ScoredHit,
    TagJob,
    VectorFilter,
)
from openknowledge_core.ingestion.ports import ExportGuardSource, PartStore


class RunStore(PartStore, Protocol):
    async def replace(self, path: ObjectPath, data: bytes, *, content_type: str) -> None:
        """Write a small document, replacing any object at ``path``."""
        ...

    async def delete(self, path: ObjectPath, generation: int) -> bool:
        """Delete that generation of the object; False if it is gone or was replaced."""
        ...


class InputSource(ExportGuardSource, Protocol):
    async def shard_papers(self, width: int) -> tuple[int, dict[int, int]]:
        """The highest corpus ID of a live paper, and live papers per ``width``-ID shard."""
        ...

    async def export_inputs(self, start: int, stop: int, file: Path) -> None:
        """Write the text of live papers with IDs in ``[start, stop)`` to ``file`` as Parquet."""
        ...

    async def input_query(self) -> str:
        """The query text, whose sha256 each input receipt records."""
        ...


class EmbedJobs(Protocol):
    async def submit_embed(self, job: EmbedJob) -> str:
        """Start one task per shard and return the job's name."""
        ...

    async def active_embed_jobs(self, run: str) -> list[str]:
        """Jobs of this run that have not ended."""
        ...

    async def describe(self, name: str) -> JobSummary: ...


class TagJobs(Protocol):
    async def submit_tag(self, job: TagJob) -> str:
        """Start one tagging task per shard and return the job's name."""
        ...

    async def active_tag_jobs(self, run: str) -> list[str]:
        """Jobs of this tag run that have not ended."""
        ...

    async def describe(self, name: str) -> JobSummary: ...


class ArchetypeClassifier(Protocol):
    """The fine-tuned classifier of a bundle on disk; calibration and decisions stay in core."""

    async def count_tokens(
        self, titles: Sequence[str], abstracts: Sequence[str] | None
    ) -> list[int]:
        """Each input's tokens with the special ones, before truncation; no abstracts: titles."""
        ...

    async def logits(
        self, titles: Sequence[str], abstracts: Sequence[str] | None
    ) -> npt.NDArray[np.float32]:
        """Raw logits, shape (papers, tags, 3) for none, minor and main, truncated as trained."""
        ...

    async def device(self) -> tuple[str, dict[str, str]]: ...

    async def gpu_stats(self) -> GpuStats | None: ...


class TextEncoder(Protocol):
    async def count_tokens(self, texts: Sequence[str]) -> list[int]:
        """Each text's tokens with the special ones, before truncation."""
        ...

    async def encode(self, texts: Sequence[str]) -> npt.NDArray[np.float32]:
        """One pooled vector per text, as float32 rows, truncated to the model's limit."""
        ...

    async def device(self) -> tuple[str, dict[str, str]]:
        """The device it runs on and the versions of the libraries that compute."""
        ...

    async def gpu_stats(self) -> GpuStats | None:
        """Utilisation, memory and power sampled since the last call; None without a GPU."""
        ...


class ShardByteSource(Protocol):
    async def generation(self, path: ObjectPath) -> int | None:
        """Which writing of the shard is there; None if there is none, as for an empty ID range."""
        ...

    async def read_shard(self, path: ObjectPath, generation: int) -> bytes:
        """The whole shard, or ObjectChanged if it no longer has ``generation``."""
        ...


class ShardCache(Protocol):
    async def get(self, key: str) -> bytes | None: ...

    async def put(self, key: str, data: bytes) -> None: ...


class VectorLookup(Protocol):
    """Workload A: the vectors of known papers, for pairwise work in memory."""

    async def get_vectors(self, corpusids: Sequence[int]) -> EmbeddingBatch:
        """Unit-length vectors, with the IDs that have none in ``missing``."""
        ...


class VectorSearch(Protocol):
    """Workload B: the nearest papers of the whole corpus, best first."""

    async def search_similar(
        self,
        query_vector: npt.NDArray[np.float32],
        *,
        limit: int,
        filters: VectorFilter | None = None,
    ) -> tuple[ScoredHit, ...]:
        """The query needs no normalizing; an all-zero one is similar to nothing."""
        ...

    async def recommend(
        self,
        positive_ids: Sequence[int],
        negative_ids: Sequence[int] = (),
        *,
        limit: int,
        filters: VectorFilter | None = None,
    ) -> tuple[ScoredHit, ...]:
        """Papers like the positive ones and unlike the negative ones, without any of them."""
        ...


class VectorStore(VectorLookup, VectorSearch, Protocol):
    """Both workloads, from one backend or two."""


class ClickHouseVectorRows(Protocol):
    async def fetch_int8_rows(self, corpusids: Sequence[int]) -> Sequence[tuple[int, bytes, float]]:
        """Each stored paper's ID, its signed int8 values as bytes and their scale, in any order.

        The values times the scale are the model's raw output, not a unit vector.
        """
        ...


class PaperVectorTable(Protocol):
    """One run's rows in the table that serves lookups by corpus ID."""

    async def dim(self) -> int:
        """The values of a vector, which the table fixes."""
        ...

    async def disk(self) -> DiskSpace:
        """The disk the table is on. What running merges will still write counts as used."""
        ...

    async def papers(self, width: int, shards: range) -> dict[int, dict[int, int]]:
        """Per ``width``-ID shard that has rows: its papers by shard object generation."""
        ...

    async def insert(self, file: Path, generation: int) -> int:
        """Insert a ``write_lookup_rows`` file as one block, so either all of it or nothing."""
        ...
