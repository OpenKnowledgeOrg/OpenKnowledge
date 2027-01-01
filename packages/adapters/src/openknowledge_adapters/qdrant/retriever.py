"""Qdrant query-side retriever implementing the core ``VectorSearch`` port."""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any, cast
from urllib.parse import quote

from pydantic import BaseModel, ValidationError

from openknowledge_adapters.qdrant.config import QdrantConfig
from openknowledge_adapters.qdrant.transport import HttpxQdrantTransport
from openknowledge_contracts.vectors import VectorContract, collection_name
from openknowledge_core.embedding_runs.models import ScoredHit, VectorFilter
from openknowledge_core.vectors.errors import VectorRejected
from openknowledge_core.vectors.models import (
    CollectionName,
    VectorArray,
    corpus_mean_digest,
    transform_vector,
)


class _ScoredPoint(BaseModel):
    id: int | str
    score: float


class _QueryResult(BaseModel):
    points: list[_ScoredPoint] = []


class _QueryResponse(BaseModel):
    result: _QueryResult


def translate_filter(filters: VectorFilter | None) -> dict[str, Any] | None:
    """Translate core ``VectorFilter`` into Qdrant's ``filter.must`` payload syntax."""
    if filters is None:
        return None
    must: list[dict[str, Any]] = []
    if filters.year_min is not None or filters.year_max is not None:
        year_range: dict[str, int] = {}
        if filters.year_min is not None:
            year_range["gte"] = filters.year_min
        if filters.year_max is not None:
            year_range["lte"] = filters.year_max
        must.append({"key": "year", "range": year_range})
    if filters.citation_count_min is not None:
        must.append({"key": "citation_count", "range": {"gte": filters.citation_count_min}})
    if filters.has_abstract is not None:
        must.append({"key": "has_abstract", "match": {"value": filters.has_abstract}})
    if filters.is_open_access is not None:
        must.append({"key": "is_open_access", "match": {"value": filters.is_open_access}})
    if filters.fields:
        must.append({"key": "fields", "match": {"any": list(filters.fields)}})
    if filters.archetypes:
        must.append({"key": "archetypes", "match": {"any": list(filters.archetypes)}})
    return {"must": must} if must else None


class QdrantRetriever:
    """Qdrant ``/points/query`` implementation of ``VectorSearch``."""

    def __init__(
        self,
        transport: HttpxQdrantTransport,
        config: QdrantConfig,
        *,
        target: CollectionName,
        contract: VectorContract,
        corpus_mean: VectorArray | None = None,
    ) -> None:
        self._transport = transport
        self._config = config
        self._target = target
        self._contract = contract
        self._corpus_mean = None if corpus_mean is None else corpus_mean.copy()
        self._path: str | None = None

    async def verify_contract(self) -> str:
        """Resolve ``target``, verify name prefix + dim + distance, and pin queries to it.

        Prevents silently querying a ``raw`` collection with ``corpus_centered`` query vectors,
        accepting arbitrary unversioned collection names, or racing with an alias switch.
        """
        self._path = None
        if self._contract.transform_mode == "corpus_centered" and (
            self._corpus_mean is None
            or corpus_mean_digest(self._corpus_mean) != self._contract.corpus_mean_sha256
        ):
            raise VectorRejected("query corpus mean does not match the vector contract")
        resolved = self._target
        aliases_resp = await self._transport.get_json("/aliases")
        result_raw = aliases_resp.get("result")
        result_map: dict[str, Any] = (
            cast("dict[str, Any]", result_raw) if isinstance(result_raw, dict) else {}
        )
        aliases_raw = result_map.get("aliases")
        if isinstance(aliases_raw, list):
            for entry in cast("list[object]", aliases_raw):
                if isinstance(entry, dict):
                    item = cast("dict[str, object]", entry)
                    if item.get("alias_name") == self._target:
                        resolved = str(item.get("collection_name", self._target))
                        break

        expected_tag = collection_name(self._contract, generation_id="")
        if not re.fullmatch(
            re.escape(expected_tag) + r"(?:\d{4}-\d{2}-\d{2}-)?[0-9a-f]{12}", resolved
        ):
            raise VectorRejected(
                f"Qdrant target {self._target!r} resolves to {resolved!r}, which does not match "
                f"expected contract prefix {expected_tag!r}"
            )
        desc = await self._transport.get_json(f"/collections/{quote(resolved, safe='')}")
        desc_res = desc.get("result")
        desc_map: dict[str, Any] = (
            cast("dict[str, Any]", desc_res) if isinstance(desc_res, dict) else {}
        )
        cfg_raw = desc_map.get("config")
        cfg_map: dict[str, Any] = (
            cast("dict[str, Any]", cfg_raw) if isinstance(cfg_raw, dict) else {}
        )
        params_raw = cfg_map.get("params")
        params_map: dict[str, Any] = (
            cast("dict[str, Any]", params_raw) if isinstance(params_raw, dict) else {}
        )
        vectors_raw = params_map.get("vectors")
        vec_map: dict[str, Any] = (
            cast("dict[str, Any]", vectors_raw) if isinstance(vectors_raw, dict) else {}
        )
        expected_distance = "Cosine" if self._contract.distance == "cosine" else "Dot"
        if (
            vec_map.get("size") != self._contract.dim
            or vec_map.get("distance") != expected_distance
        ):
            raise VectorRejected(
                f"Qdrant collection {resolved!r} vector params {vec_map!r} do not match "
                f"dim={self._contract.dim}, distance={expected_distance!r}"
            )
        # Pin subsequent queries to the verified physical generation (no TOCTOU alias drift).
        self._path = f"/collections/{quote(resolved, safe='')}/points/query"
        return resolved

    async def search_similar(
        self,
        query_vector: VectorArray,
        *,
        limit: int,
        filters: VectorFilter | None = None,
        score_threshold: float | None = None,
    ) -> tuple[ScoredHit, ...]:
        if limit < 1:
            raise ValueError("limit must be at least 1")
        unit = transform_vector(
            query_vector,
            dim=self._contract.dim,
            transform_mode=self._contract.transform_mode,
            corpus_mean=self._corpus_mean,
        )
        if unit is None:
            return ()
        body: dict[str, Any] = {
            "query": [float(v) for v in unit.tolist()],
            "limit": limit,
            "with_payload": False,
            "with_vector": False,
            "params": {
                "quantization": {
                    "rescore": True,
                    "oversampling": self._config.rescore_oversampling,
                }
            },
        }
        if translated := translate_filter(filters):
            body["filter"] = translated
        if score_threshold is not None:
            body["score_threshold"] = score_threshold
        return await self._query(body)

    async def recommend(
        self,
        positive_ids: Sequence[int],
        negative_ids: Sequence[int] = (),
        *,
        limit: int,
        filters: VectorFilter | None = None,
    ) -> tuple[ScoredHit, ...]:
        if limit < 1:
            raise ValueError("limit must be at least 1")
        if not positive_ids:
            raise ValueError("recommend needs at least one positive ID")
        positives = list(dict.fromkeys(int(cid) for cid in positive_ids))
        negatives = list(dict.fromkeys(int(cid) for cid in negative_ids))
        body: dict[str, Any] = {
            "query": {"recommend": {"positive": positives, "negative": negatives}},
            "limit": limit,
            "with_payload": False,
            "with_vector": False,
            "params": {
                "quantization": {
                    "rescore": True,
                    "oversampling": self._config.rescore_oversampling,
                }
            },
        }
        if translated := translate_filter(filters):
            body["filter"] = translated
        return await self._query(body)

    async def _query(self, body: dict[str, Any]) -> tuple[ScoredHit, ...]:
        if self._path is None:
            await self.verify_contract()
        assert self._path is not None
        answer = await self._transport.post_json(self._path, body)
        try:
            points = _QueryResponse.model_validate(answer).result.points
        except ValidationError:
            raise VectorRejected("Qdrant /points/query response is malformed") from None
        hits: list[ScoredHit] = []
        for point in points:
            try:
                cid = int(point.id)
            except (TypeError, ValueError):
                raise VectorRejected(f"Qdrant returned non-integer point ID {point.id!r}") from None
            hits.append(ScoredHit(corpusid=cid, score=float(point.score)))
        return tuple(hits)
