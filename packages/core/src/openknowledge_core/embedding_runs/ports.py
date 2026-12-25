"""Ports embedding runs need."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

import numpy as np
import numpy.typing as npt

from openknowledge_contracts.manifests import ObjectPath
from openknowledge_core.embedding_runs.models import EmbedJob, GpuStats, JobSummary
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
    async def read_shard(self, path: ObjectPath) -> bytes | None:
        """The whole shard at ``path``, or None if there is none, as for an empty ID range."""
        ...


class ShardCache(Protocol):
    async def get(self, key: str) -> bytes | None: ...

    async def put(self, key: str, data: bytes) -> None: ...
