"""Vector stores behind one contract: lookup by ID (Workload A) and global search (Workload B).

Every vector that leaves or queries a store has unit length, so a dot product is a cosine.
Granite cosines are high and close together (unrelated papers have a median of 0.69), so compare
them only with each other and never with a fixed threshold.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import numpy.typing as npt

from openknowledge_core.embedding_runs.errors import VectorStoreInvalid
from openknowledge_core.embedding_runs.models import (
    EmbeddingBatch,
    PaperMetadataPayload,
    ScoredHit,
    TextSource,
    VectorFilter,
)
from openknowledge_core.embedding_runs.ports import (
    ClickHouseVectorRows,
    VectorLookup,
    VectorSearch,
)
from openknowledge_core.embedding_runs.provider import InMemoryEmbeddingProvider, distinct
from openknowledge_core.embedding_runs.shards import (
    MAX_CORPUSID,
    dequantize_int8,
    l2_normalize,
)

__all__ = [
    "ClickHouseVectorLookup",
    "CompositeVectorStore",
    "InMemoryVectorStore",
    "PaperMetadataPayload",
    "ScoredHit",
    "VectorFilter",
    "mmr_select",
    "pairwise_cosine_matrix",
]

# 2 * positives - negatives, up to length: the direction vector databases average examples to.
_NEGATIVE_WEIGHT = 0.5


class InMemoryVectorStore(InMemoryEmbeddingProvider):
    """Exact search over vectors held in memory: for tests, offline work and small corpora.

    A paper without ``metadata`` is found only when no filter is set.
    """

    def __init__(
        self,
        vectors: Mapping[int, npt.NDArray[np.floating]],
        *,
        model_id: str,
        dim: int,
        run: str | None = None,
        text_sources: Mapping[int, TextSource] | None = None,
        metadata: Mapping[int, PaperMetadataPayload] | None = None,
        neg_weight: float = _NEGATIVE_WEIGHT,
    ) -> None:
        super().__init__(vectors, model_id=model_id, dim=dim, run=run, text_sources=text_sources)
        self._ids = sorted(self._vectors)
        self._rows = {corpusid: row for row, corpusid in enumerate(self._ids)}
        rows = [self._vectors[corpusid] for corpusid in self._ids]
        self._matrix = np.array(rows, dtype=np.float32).reshape(-1, dim)
        self._metadata = dict(metadata or {})
        self._neg_weight = neg_weight

    async def search_similar(
        self,
        query_vector: npt.NDArray[np.float32],
        *,
        limit: int,
        filters: VectorFilter | None = None,
    ) -> tuple[ScoredHit, ...]:
        return self._nearest(query_vector, limit=limit, filters=filters, excluded=())

    async def recommend(
        self,
        positive_ids: Sequence[int],
        negative_ids: Sequence[int] = (),
        *,
        limit: int,
        filters: VectorFilter | None = None,
    ) -> tuple[ScoredHit, ...]:
        """Examples the store does not hold are left out; without a positive one, no hits."""
        positive, negative = _examples(positive_ids, negative_ids)
        liked = [self._vectors[key] for key in positive if key in self._vectors]
        disliked = [self._vectors[key] for key in negative if key in self._vectors]
        query = np.zeros(self.dim, dtype=np.float32)
        if liked:
            query += np.mean(liked, axis=0)
            if disliked:
                query -= self._neg_weight * np.mean(disliked, axis=0)
        return self._nearest(query, limit=limit, filters=filters, excluded=positive + negative)

    def _nearest(
        self,
        query_vector: npt.NDArray[np.float32],
        *,
        limit: int,
        filters: VectorFilter | None,
        excluded: tuple[int, ...],
    ) -> tuple[ScoredHit, ...]:
        _check_limit(limit)
        query = _unit_query(query_vector, self.dim)
        if not query.any():
            return ()
        keep = np.ones(len(self._ids), dtype=bool)
        keep[[self._rows[key] for key in excluded if key in self._rows]] = False
        if filters is not None:
            unknown = PaperMetadataPayload()
            keep &= np.array(
                [filters.matches(self._metadata.get(key, unknown)) for key in self._ids],
                dtype=bool,
            )
        kept = np.flatnonzero(keep)
        scores = self._matrix[kept] @ query
        # Stable over ascending IDs, so equal scores are ordered by ID and results repeat.
        best = np.argsort(-scores, kind="stable")[:limit]
        return tuple(
            ScoredHit(corpusid=self._ids[int(kept[at])], score=float(scores[at])) for at in best
        )


class CompositeVectorStore:
    """Lookup from one backend and search from another, as one ``VectorStore``.

    Both must hold vectors of the same model, or similarities between the two mean nothing.
    """

    def __init__(self, lookup: VectorLookup, search: VectorSearch) -> None:
        self._lookup = lookup
        self._search = search

    async def get_vectors(self, corpusids: Sequence[int]) -> EmbeddingBatch:
        return await self._lookup.get_vectors(corpusids)

    async def search_similar(
        self,
        query_vector: npt.NDArray[np.float32],
        *,
        limit: int,
        filters: VectorFilter | None = None,
    ) -> tuple[ScoredHit, ...]:
        return await self._search.search_similar(query_vector, limit=limit, filters=filters)

    async def recommend(
        self,
        positive_ids: Sequence[int],
        negative_ids: Sequence[int] = (),
        *,
        limit: int,
        filters: VectorFilter | None = None,
    ) -> tuple[ScoredHit, ...]:
        return await self._search.recommend(
            positive_ids, negative_ids, limit=limit, filters=filters
        )


class ClickHouseVectorLookup:
    """Unit vectors from a table of signed int8 values and a scale per paper."""

    def __init__(
        self, rows: ClickHouseVectorRows, dim: int, model_id: str, *, run: str | None = None
    ) -> None:
        self._rows = rows
        self._dim = dim
        self._model_id = model_id
        self._run = run

    async def get_vectors(self, corpusids: Sequence[int]) -> EmbeddingBatch:
        ids = _point_ids(corpusids)
        rows = await self._rows.fetch_int8_rows(ids) if ids else ()
        for corpusid, values, scale in rows:
            if len(values) != self._dim:
                raise VectorStoreInvalid(
                    f"ClickHouse gave {len(values)} bytes for corpus ID {corpusid}, not {self._dim}"
                )
            if scale <= 0:
                raise VectorStoreInvalid(
                    f"ClickHouse gave the scale {scale} for corpus ID {corpusid}"
                )
        quantized = np.frombuffer(b"".join(values for _, values, _ in rows), dtype=np.int8)
        scales = np.array([scale for _, _, scale in rows], dtype=np.float32)
        vectors = dequantize_int8(quantized.reshape(-1, self._dim), scales)
        found = {row[0]: vector for row, vector in zip(rows, vectors, strict=True)}
        return await _batch(
            found, corpusids, "ClickHouse", dim=self._dim, model_id=self._model_id, run=self._run
        )


async def _batch(
    found: Mapping[int, npt.NDArray[np.floating]],
    corpusids: Sequence[int],
    backend: str,
    *,
    dim: int,
    model_id: str,
    run: str | None = None,
) -> EmbeddingBatch:
    """A backend's vectors, checked and normalized as the in-memory provider does it."""
    try:
        provider = InMemoryEmbeddingProvider(found, model_id=model_id, dim=dim, run=run)
    except ValueError as exc:
        raise VectorStoreInvalid(f"{backend} gave an unusable vector: {exc}") from None
    return await provider.fetch(corpusids)


def _point_ids(corpusids: Sequence[int]) -> list[int]:
    """The distinct IDs a UInt64 can hold; the others are in no store."""
    return [corpusid for corpusid in distinct(corpusids) if 0 <= corpusid <= MAX_CORPUSID]


def _examples(
    positive_ids: Sequence[int], negative_ids: Sequence[int]
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    if not len(positive_ids):
        raise ValueError("recommend needs at least one positive ID")
    return distinct(positive_ids), distinct(negative_ids)


def _check_limit(limit: int) -> None:
    if limit < 1:
        raise ValueError("limit must be at least 1")


def _unit_query(query_vector: npt.NDArray[np.float32], dim: int) -> npt.NDArray[np.float32]:
    query = np.asarray(query_vector, dtype=np.float32)
    if query.shape != (dim,):
        raise ValueError(f"the query vector has shape {query.shape}, not ({dim},)")
    return _unit_rows(query[None], "the query vector")[0]


def _unit_rows(vectors: npt.NDArray[np.float32], what: str) -> npt.NDArray[np.float32]:
    rows = np.asarray(vectors, dtype=np.float32)
    if not np.isfinite(rows).all():
        raise ValueError(f"{what} has NaN or infinite values")
    return l2_normalize(rows)


def pairwise_cosine_matrix(vectors: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
    """Every row against every row, within [-1, 1]; an all-zero row is similar to nothing."""
    unit = _unit_rows(vectors, "a vector")
    similar = unit @ unit.T
    # Rounding can pass 1, which would make a distance such as sqrt(1 - cosine) NaN.
    return np.clip(similar, -1.0, 1.0, out=similar)


def mmr_select(
    query_vector: npt.NDArray[np.float32],
    candidate_ids: Sequence[int],
    candidate_vectors: npt.NDArray[np.float32],
    *,
    limit: int,
    lambda_mult: float = 0.5,
) -> tuple[int, ...]:
    """Up to ``limit`` candidates close to the query but unlike each other, in the order picked.

    Maximal Marginal Relevance: after the most relevant one, each pick maximizes ``lambda_mult *
    relevance - (1 - lambda_mult) * similarity`` to its nearest earlier pick. Ties go to the
    earlier candidate. A similarity that all vectors share, as Granite's do, adds the same to
    every candidate, so ``lambda_mult`` weighs only the differences.
    """
    _check_limit(limit)
    if not 0.0 <= lambda_mult <= 1.0:
        raise ValueError("lambda_mult must be between 0 and 1")
    if len(candidate_ids) != len(candidate_vectors):
        raise ValueError(f"{len(candidate_ids)} IDs for {len(candidate_vectors)} vectors")
    if not len(candidate_ids):
        return ()
    unit = _unit_rows(candidate_vectors, "a candidate vector")
    relevance = unit @ _unit_query(query_vector, unit.shape[1])
    pick = int(np.argmax(relevance))
    picked = [pick]
    nearest = unit @ unit[pick]
    while len(picked) < min(limit, len(candidate_ids)):
        gain = lambda_mult * relevance - (1.0 - lambda_mult) * nearest
        gain[picked] = -np.inf
        pick = int(np.argmax(gain))
        picked.append(pick)
        nearest = np.maximum(nearest, unit @ unit[pick])
    return tuple(int(candidate_ids[index]) for index in picked)
