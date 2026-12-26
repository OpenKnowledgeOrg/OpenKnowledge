"""Paper vectors by corpus ID, always at unit length, whichever model or store they come from."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from openknowledge_contracts.manifests import ObjectPath
from openknowledge_core.embedding_runs.errors import ShardInvalid
from openknowledge_core.embedding_runs.models import (
    GRANITE_R2_V1,
    EmbeddingBatch,
    Precision,
    RunConfig,
    RunPaths,
    TextSource,
)
from openknowledge_core.embedding_runs.ports import ShardByteSource, ShardCache
from openknowledge_core.embedding_runs.shards import (
    MAX_CORPUSID,
    l2_normalize,
    read_shard_vectors,
)
from openknowledge_core.embedding_runs.threads import finish_in_thread

log = logging.getLogger(__name__)


def distinct(corpusids: Iterable[int]) -> tuple[int, ...]:
    """In the order first asked, as plain ints so NumPy IDs work as keys."""
    return tuple(dict.fromkeys(int(corpusid) for corpusid in corpusids))


@dataclass(frozen=True)
class _ShardRead:
    vectors: dict[int, npt.NDArray[np.float32]]
    sources: dict[int, TextSource]
    cached: bool = False


class GraniteParquetProvider:
    """An embedding run's vectors, read from its ``ok-emb-v1`` shards.

    A paper's shard follows from its ID, so no index is consulted. Each touched shard is read
    whole, and up to ``max_concurrency`` of them are in memory at once, about 0.2 GB each, over all
    fetches of this provider, which share one event loop. A store failure aborts the fetch; a rerun
    takes the shards already read from the cache.
    """

    def __init__(
        self,
        paths: RunPaths,
        source: ShardByteSource,
        config: RunConfig = GRANITE_R2_V1,
        precision: Precision = "int8",
        cache: ShardCache | None = None,
        max_concurrency: int = 4,
    ) -> None:
        if paths.run != config.run:
            raise ValueError(f"paths are of run {paths.run!r}, the config of {config.run!r}")
        if precision not in config.precisions:
            raise ValueError(f"run {config.run!r} has no {precision} vectors")
        if max_concurrency < 1:
            raise ValueError("max_concurrency must be at least 1")
        self._paths = paths
        self._source = source
        self._config = config
        self._precision: Precision = precision
        self._cache = cache
        self._gate = asyncio.Semaphore(max_concurrency)

    @property
    def model_id(self) -> str:
        return self._config.model_id

    @property
    def dim(self) -> int:
        return self._config.dim

    async def fetch(self, corpusids: Sequence[int]) -> EmbeddingBatch:
        wanted = distinct(corpusids)
        shards: dict[int, list[int]] = {}
        for corpusid in wanted:
            if 0 <= corpusid <= MAX_CORPUSID:  # any other ID is in no shard
                shards.setdefault(corpusid // self._config.shard_width, []).append(corpusid)

        async def read(shard: int) -> _ShardRead:
            async with self._gate:
                return await self._read(self._paths.vectors(shard), shards[shard])

        try:
            async with asyncio.TaskGroup() as group:
                tasks = [group.create_task(read(shard)) for shard in sorted(shards)]
        except ExceptionGroup as failed:
            raise failed.exceptions[0] from None
        reads = [task.result() for task in tasks]
        vectors = {key: vector for found in reads for key, vector in found.vectors.items()}
        sources: dict[int, TextSource] = {}
        for found in reads:
            sources.update(found.sources)
        present = [corpusid for corpusid in wanted if corpusid in vectors]
        return EmbeddingBatch(
            model_id=self.model_id,
            run=self._config.run,
            dim=self.dim,
            vectors={corpusid: vectors[corpusid] for corpusid in present},
            missing=tuple(corpusid for corpusid in wanted if corpusid not in vectors),
            text_sources={corpusid: sources[corpusid] for corpusid in present},
            shards_touched=len(shards),
            cache_hits=sum(found.cached for found in reads),
        )

    async def get_vectors(self, corpusids: Sequence[int]) -> EmbeddingBatch:
        """``fetch`` under the name the ``VectorLookup`` port gives it."""
        return await self.fetch(corpusids)

    async def _read(self, path: ObjectPath, corpusids: list[int]) -> _ShardRead:
        generation = await self._source.generation(path)
        if generation is None:
            return _ShardRead({}, {})
        key = f"{path}#{generation}"  # so a shard embedded again is not served from an old copy
        cached = await self._cached(key)
        if cached is not None:
            try:
                return await self._extract(path, cached, corpusids, cached=True)
            except ShardInvalid as exc:
                log.warning("the cached copy is unusable, reading it again: %s", exc)
        data = await self._source.read_shard(path, generation)
        found = await self._extract(path, data, corpusids)
        if self._cache is not None:
            try:
                await self._cache.put(key, data)
            except OSError as exc:  # such as a full disk, which does not make the vectors wrong
                log.warning("could not cache %s: %s", key, exc)
        return found

    async def _cached(self, key: str) -> bytes | None:
        if self._cache is None:
            return None
        try:
            return await self._cache.get(key)
        except OSError as exc:
            log.warning("could not read %s from the cache: %s", key, exc)
            return None

    async def _extract(
        self, path: ObjectPath, data: bytes, corpusids: list[int], *, cached: bool = False
    ) -> _ShardRead:
        try:
            vectors, sources = await finish_in_thread(
                read_shard_vectors,
                data,
                corpusids,
                self._config,
                precision=self._precision,
            )
        except ShardInvalid as exc:
            raise ShardInvalid(f"{path}: {exc}") from None
        for vector in vectors.values():
            if vector.shape != (self.dim,):
                raise ShardInvalid(f"{path} has vectors of {vector.size}, not {self.dim}")
        return _ShardRead(vectors, sources, cached)


class NullEmbeddingProvider:
    """No embeddings: every ID is missing, so a caller falls back to its other signals."""

    @property
    def model_id(self) -> str:
        return "none"

    @property
    def dim(self) -> int:
        return 0

    async def fetch(self, corpusids: Sequence[int]) -> EmbeddingBatch:
        return EmbeddingBatch(
            model_id=self.model_id,
            run=None,
            dim=self.dim,
            vectors={},
            missing=distinct(corpusids),
        )

    async def get_vectors(self, corpusids: Sequence[int]) -> EmbeddingBatch:
        """``fetch`` under the name the ``VectorLookup`` port gives it."""
        return await self.fetch(corpusids)


class InMemoryEmbeddingProvider:
    """Vectors held in memory, normalized once: for tests, fixtures and other models' output."""

    def __init__(
        self,
        vectors: Mapping[int, npt.NDArray[np.floating]],
        *,
        model_id: str,
        dim: int,
        run: str | None = None,
        text_sources: Mapping[int, TextSource] | None = None,
    ) -> None:
        for corpusid, vector in vectors.items():
            if vector.shape != (dim,):
                raise ValueError(f"corpus ID {corpusid} has shape {vector.shape}, not ({dim},)")
        rows = np.array(list(vectors.values()), dtype=np.float32).reshape(len(vectors), dim)
        if not np.isfinite(rows).all():
            raise ValueError("a vector has NaN or infinite values")
        unit = l2_normalize(rows)
        unit.setflags(write=False)  # shared by every batch
        self._model_id = model_id
        self._dim = dim
        self._run = run
        self._vectors = {int(corpusid): row for corpusid, row in zip(vectors, unit, strict=True)}
        self._sources: dict[int, TextSource] = dict(text_sources or {})

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def dim(self) -> int:
        return self._dim

    async def fetch(self, corpusids: Sequence[int]) -> EmbeddingBatch:
        wanted = distinct(corpusids)
        present = [corpusid for corpusid in wanted if corpusid in self._vectors]
        kept: dict[int, TextSource] = {
            corpusid: self._sources[corpusid] for corpusid in present if corpusid in self._sources
        }
        return EmbeddingBatch(
            model_id=self.model_id,
            run=self._run,
            dim=self.dim,
            vectors={corpusid: self._vectors[corpusid] for corpusid in present},
            missing=tuple(corpusid for corpusid in wanted if corpusid not in self._vectors),
            text_sources=kept,
        )

    async def get_vectors(self, corpusids: Sequence[int]) -> EmbeddingBatch:
        """``fetch`` under the name the ``VectorLookup`` port gives it."""
        return await self.fetch(corpusids)
