"""Qdrant write, finalize, inspect, publish, and snapshot adapter.

Encapsulates all Qdrant-specific details behind the narrow ``VectorSink`` and
``VectorSnapshotStore`` ports:
- Translates ``VectorContract`` into Qdrant 1.15-1.17 (``binary``/``scalar`` + ``on_disk``) or
  Qdrant 1.18+ (``turbo`` + memory tiers) payloads.
- Creates all payload indexes BEFORE bulk upload while ``indexing_threshold=0`` so HNSW builds
  filter-aware links on the first optimization pass.
- Reads back collection settings after creation (Qdrant returns 200 to unknown keys, and uses
  plural ``optimizers_config`` on PUT/PATCH vs singular ``optimizer_config`` on GET).
- Enforces serialized JSON byte limits well under Qdrant's 32 MiB default cap with ``wait=true``.
- Polls ``finalize()`` without trusting a transient pre-optimization ``green``, verifies exact
  ``/points/count``, and runs an optional retrieval smoke probe.
"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Awaitable, Callable, Iterator, Mapping, Sequence
from typing import Any, Literal, cast
from urllib.parse import quote

from pydantic import BaseModel, NonNegativeInt, ValidationError

from openknowledge_adapters.qdrant.config import QdrantConfig
from openknowledge_adapters.qdrant.transport import HttpxQdrantTransport, QdrantHttpError
from openknowledge_contracts.vectors import CollectionSpec, VectorContract
from openknowledge_core.vectors.errors import (
    VectorBatchRefused,
    VectorRejected,
    VectorUnavailable,
)
from openknowledge_core.vectors.models import (
    CollectionName,
    GenerationInspection,
    SnapshotDescription,
    VectorPoint,
)

MAX_SERIALIZED_BATCH_BYTES = 24 * 1024 * 1024
"""Serialized JSON ceiling per upsert request (Qdrant max_request_size_mb defaults to 32 MiB)."""

_DISTANCE_MAP = {"cosine": "Cosine", "dot": "Dot"}
_BINARY_ENCODING_MAP = {
    "1bit": "one_bit",
    "1.5bit": "one_and_half_bits",
    "2bit": "two_bits",
}
_TURBO_BITS_MAP = {"1bit": "bits1", "1.5bit": "bits1_5", "2bit": "bits2"}


class _CollectionResult(BaseModel):
    status: str
    optimizer_status: str | dict[str, Any]
    segments_count: NonNegativeInt | None = None
    points_count: NonNegativeInt | None = None
    indexed_vectors_count: NonNegativeInt | None = None
    config: dict[str, Any] = {}
    payload_schema: dict[str, dict[str, Any]] = {}


class _CollectionResponse(BaseModel):
    result: _CollectionResult


class _UpdateResult(BaseModel):
    status: str


class _UpdateResponse(BaseModel):
    result: _UpdateResult


class _CountResult(BaseModel):
    count: NonNegativeInt


class _CountResponse(BaseModel):
    result: _CountResult


class _AliasEntry(BaseModel):
    alias_name: str
    collection_name: str


class _AliasesResult(BaseModel):
    aliases: list[_AliasEntry] = []


class _AliasesResponse(BaseModel):
    result: _AliasesResult


class _SnapshotResult(BaseModel):
    name: str
    size: NonNegativeInt = 0
    checksum: str | None = None


class _SnapshotResponse(BaseModel):
    result: _SnapshotResult


def collection_create_body(contract: VectorContract) -> dict[str, Any]:
    """Build Qdrant PUT ``/collections/{name}`` body from ``contract`` in bulk-load mode.

    Version gating:
    - ``use_memory_tiers=True`` (Qdrant 1.20+): emits ``memory`` tiers, ``turbo4``/``turbo8``,
      and optional ``id_tracker.memory``.
    - ``quantization_mode="turbo"`` with ``use_memory_tiers=False`` (Qdrant 1.18): emits
      ``turbo.always_ram`` with ``on_disk`` flags (no memory tiers).
    - ``quantization_mode`` in ``("binary", "scalar")`` (Qdrant 1.15-1.17): emits ``on_disk`` and
      ``always_ram``.
    """
    spec = contract.collection_spec
    distance = _DISTANCE_MAP[contract.distance]
    if spec.quantization_mode == "turbo" and spec.use_memory_tiers:
        vectors: dict[str, Any] = {
            "size": contract.dim,
            "distance": distance,
            "datatype": spec.vector_datatype,
            "memory": spec.vectors_memory or ("cold" if spec.vectors_on_disk else "cached"),
        }
        codes_mem = spec.codes_memory or ("pinned" if spec.quantization_always_ram else "cached")
        quantization: dict[str, Any] = {
            "turbo": {
                "bits": _TURBO_BITS_MAP[spec.quantization_bits],
                "memory": codes_mem,
            }
        }
        hnsw: dict[str, Any] = {
            "m": spec.hnsw_m,
            "ef_construct": spec.hnsw_ef_construct,
            "memory": spec.hnsw_memory or ("cold" if spec.hnsw_on_disk else "cached"),
        }
        body: dict[str, Any] = {
            "vectors": vectors,
            "shard_number": spec.shards,
            "hnsw_config": hnsw,
            "quantization_config": quantization,
            "optimizers_config": {"indexing_threshold": spec.indexing_threshold_bulk},
        }
        if spec.id_tracker_memory is not None:
            body["id_tracker"] = {"memory": spec.id_tracker_memory}
        return body

    vectors = {
        "size": contract.dim,
        "distance": distance,
        "datatype": spec.vector_datatype,
        "on_disk": spec.vectors_on_disk,
    }
    if spec.quantization_mode == "turbo":
        quantization = {
            "turbo": {
                "bits": _TURBO_BITS_MAP[spec.quantization_bits],
                "always_ram": spec.quantization_always_ram,
            }
        }
    elif spec.quantization_mode == "scalar":
        quantization = {
            "scalar": {
                "type": "int8",
                "always_ram": spec.quantization_always_ram,
            }
        }
    else:
        quantization = {
            "binary": {
                "encoding": _BINARY_ENCODING_MAP[spec.quantization_bits],
                "always_ram": spec.quantization_always_ram,
            }
        }
    return {
        "vectors": vectors,
        "shard_number": spec.shards,
        "on_disk_payload": spec.payload_on_disk,
        "hnsw_config": {
            "m": spec.hnsw_m,
            "ef_construct": spec.hnsw_ef_construct,
            "on_disk": spec.hnsw_on_disk,
        },
        "quantization_config": quantization,
        "optimizers_config": {"indexing_threshold": spec.indexing_threshold_bulk},
    }


def payload_index_schema(spec: CollectionSpec, field_type: str) -> dict[str, Any]:
    """Payload index schema matching either Qdrant 1.15-1.18 ``on_disk`` or 1.20+ ``memory``."""
    if spec.quantization_mode == "turbo" and spec.use_memory_tiers:
        tier = spec.payload_index_memory or ("cold" if spec.payload_on_disk else "cached")
        return {"type": field_type, "memory": tier}
    return {"type": field_type, "on_disk": spec.payload_on_disk}


def _differences(wanted: Mapping[str, Any], held: object, prefix: str = "") -> Iterator[str]:
    has = cast("Mapping[str, Any]", held if isinstance(held, Mapping) else {})
    for key, value in wanted.items():
        if isinstance(value, Mapping):
            yield from _differences(
                cast("Mapping[str, Any]", value), has.get(key), f"{prefix}{key}."
            )
        elif has.get(key) != value:
            yield f"{prefix}{key} is {has.get(key)!r}, expected {value!r}"


def _config_differences(contract: VectorContract, held_config: Mapping[str, Any]) -> list[str]:
    """Compare Qdrant's GET ``result.config`` against ``contract`` (ignoring bulk threshold)."""
    spec_body = collection_create_body(contract)
    # Qdrant GET returns vectors/shard_number/on_disk_payload/id_tracker under result.config.params.
    params_expected: dict[str, Any] = {
        "vectors": spec_body["vectors"],
        "shard_number": spec_body["shard_number"],
    }
    if "on_disk_payload" in spec_body:
        params_expected["on_disk_payload"] = spec_body["on_disk_payload"]
    if "id_tracker" in spec_body:
        params_expected["id_tracker"] = spec_body["id_tracker"]
    expected: dict[str, Any] = {
        "params": params_expected,
        "hnsw_config": spec_body["hnsw_config"],
        "quantization_config": spec_body["quantization_config"],
    }
    return list(_differences(expected, held_config))


def _payload_index_differences(
    contract: VectorContract, payload_schema: Mapping[str, Mapping[str, Any]]
) -> list[str]:
    diffs: list[str] = []
    for field in contract.payload_fields:
        entry = payload_schema.get(field.name)
        if entry is None:
            diffs.append(f"missing payload index on {field.name!r}")
            continue
        expected_schema = payload_index_schema(contract.collection_spec, field.type)
        # Qdrant reports either data_type + params or flat type; check params when present.
        params = entry.get("params")
        if isinstance(params, Mapping):
            diffs.extend(
                _differences(
                    expected_schema,
                    cast("Mapping[str, Any]", params),
                    f"payload_schema.{field.name}.params.",
                )
            )
        elif entry.get("data_type") != field.type:
            diffs.append(
                f"payload_schema.{field.name}.data_type is {entry.get('data_type')!r}, "
                f"expected {field.type!r}"
            )
    return diffs


def _parse_optimizer_status(raw: str | dict[str, Any]) -> tuple[bool, str | None]:
    if raw == "ok":
        return True, None
    if isinstance(raw, dict):
        err = raw.get("error")
        return False, str(err) if err is not None else json.dumps(raw)
    return False, str(raw)


def _normalize_status(raw: str) -> Literal["green", "yellow", "grey", "red"]:
    lowered = raw.lower()
    if lowered == "green":
        return "green"
    if lowered == "yellow":
        return "yellow"
    if lowered == "red":
        return "red"
    return "grey"


class QdrantSink:
    """Qdrant implementation of ``VectorSink`` and ``VectorSnapshotStore``."""

    def __init__(
        self,
        transport: HttpxQdrantTransport,
        config: QdrantConfig,
        *,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        max_batch_bytes: int = MAX_SERIALIZED_BATCH_BYTES,
    ) -> None:
        self._transport = transport
        self._config = config
        self._sleep = sleep
        self._max_batch_bytes = max_batch_bytes

    def _path(self, collection: CollectionName) -> str:
        return f"/collections/{quote(collection, safe='')}"

    async def prepare_generation(
        self, collection: CollectionName, contract: VectorContract
    ) -> bool:
        """Create collection with bulk threshold and all payload indexes BEFORE any point writes."""
        created = False
        held = await self._describe(collection)
        if held is None:
            try:
                await self._transport.put_json(
                    self._path(collection), collection_create_body(contract)
                )
                created = True
            except QdrantHttpError as exc:
                if exc.status != 409:
                    raise
            held = await self._require(collection)

        if diffs := _config_differences(contract, held.config):
            raise VectorRejected(
                f"Qdrant collection {collection!r} differs from contract: {'; '.join(diffs)}"
            )

        optimizer = held.config.get("optimizer_config")
        if (
            not isinstance(optimizer, dict)
            or cast("dict[str, Any]", optimizer).get("indexing_threshold")
            != contract.collection_spec.indexing_threshold_bulk
        ):
            raise VectorRejected(f"collection {collection!r} is not in bulk mode, refusing writes")
        missing = [f for f in contract.payload_fields if f.name not in held.payload_schema]
        if missing and (held.points_count or 0) > 0:
            names = ", ".join(f.name for f in missing)
            raise VectorRejected(
                f"Qdrant collection {collection!r} already holds points without payload indexes "
                f"on {names}; build into a fresh collection generation"
            )
        for field in missing:
            await self._checked_put(
                f"{self._path(collection)}/index",
                {
                    "field_name": field.name,
                    "field_schema": payload_index_schema(contract.collection_spec, field.type),
                },
            )
        if missing:
            held = await self._require(collection)
        if idx_diffs := _payload_index_differences(contract, held.payload_schema):
            raise VectorRejected(
                f"Qdrant collection {collection!r} payload indexes mismatch: {'; '.join(idx_diffs)}"
            )
        return created

    async def write_batch(self, collection: CollectionName, points: Sequence[VectorPoint]) -> None:
        """Send points with ``wait=true``, auto-splitting if serialized JSON nears 32 MiB."""
        if not points:
            return
        chunks: list[list[dict[str, Any]]] = []
        current: list[dict[str, Any]] = []
        current_bytes = 16  # {"points":[]}
        for point in points:
            item = {
                "id": point.corpusid,
                "vector": list(point.vector),
                "payload": point.payload,
            }
            encoded_len = len(json.dumps(item, separators=(",", ":")).encode("utf-8")) + 1
            if encoded_len + 16 > self._max_batch_bytes:
                raise VectorBatchRefused(
                    f"single point {point.corpusid} exceeds batch limit of "
                    f"{self._max_batch_bytes} bytes"
                )
            if current and current_bytes + encoded_len > self._max_batch_bytes:
                chunks.append(current)
                current = []
                current_bytes = 16
            current.append(item)
            current_bytes += encoded_len
        if current:
            chunks.append(current)

        path = f"{self._path(collection)}/points"
        for chunk in chunks:
            body = json.dumps({"points": chunk}, separators=(",", ":")).encode("utf-8")
            await self._checked_put(path, body)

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
        """Validate exact point count BEFORE enabling indexing, then poll optimizer & smoke test."""
        held = await self._require(collection)
        if diffs := _config_differences(contract, held.config):
            raise VectorRejected(f"cannot finalize {collection!r}: {'; '.join(diffs)}")
        if idx_diffs := _payload_index_differences(contract, held.payload_schema):
            raise VectorRejected(
                f"cannot finalize {collection!r} with missing/mismatched payload indexes: "
                f"{'; '.join(idx_diffs)}"
            )
        # Verify exact point count BEFORE triggering an expensive HNSW build via PATCH.
        exact_count = await self._exact_count(collection)
        if expected_points is not None and exact_count != expected_points:
            raise VectorRejected(
                f"Qdrant collection {collection!r} exact point count {exact_count} "
                f"does not match expected {expected_points}"
            )

        threshold = contract.collection_spec.indexing_threshold_settled
        await self._transport.patch_json(
            self._path(collection),
            {"optimizers_config": {"indexing_threshold": threshold}},
        )

        # Read back singular optimizer_config to confirm Qdrant accepted the threshold update.
        updated = await self._require(collection)
        opt_cfg = updated.config.get("optimizer_config")
        opt_map: Mapping[str, Any] = (
            cast("Mapping[str, Any]", opt_cfg) if isinstance(opt_cfg, Mapping) else {}
        )
        if opt_map.get("indexing_threshold") != threshold:
            raise VectorRejected(
                f"Qdrant collection {collection!r} did not apply indexing_threshold={threshold}"
            )

        # Poll until green + optimizer_ok + segment-aware indexed coverage.
        # Require two consecutive healthy polls when points > 0 to avoid transient pre-optimization
        # green states immediately after PATCH.
        deadline = time.monotonic() + wait_timeout_seconds
        consecutive_ready = 0
        needed_ready = 2 if exact_count > 0 else 1
        latest = updated
        # Qdrant thresholds use stored originals, not the separate search codes.
        # Turbo dot/cosine rows include one float32 scale after the packed values.
        bytes_per_vec = {
            "float32": contract.dim * 4,
            "float16": contract.dim * 2,
            "turbo8": contract.dim + 4,
            "turbo4": (contract.dim + 1) // 2 + 4,
        }[contract.collection_spec.vector_datatype]
        while True:
            latest = await self._require(collection)
            opt_ok, opt_err = _parse_optimizer_status(latest.optimizer_status)
            status = _normalize_status(latest.status)
            if status == "red" or not opt_ok:
                raise VectorRejected(
                    f"Qdrant collection {collection!r} optimizer failed "
                    f"(status={status!r}, error={opt_err!r})"
                )
            indexed = latest.indexed_vectors_count or 0
            # Qdrant evaluates indexing_threshold per segment (KiB), not across the whole
            # collection; a small 4-shard pilot can stay legitimately green with indexed == 0.
            segment_divisor = max(contract.collection_spec.shards, latest.segments_count or 1)
            # Allow at most one below-threshold tail per segment.
            unindexed_budget = segment_divisor * ((threshold * 1024 - 1) // bytes_per_vec)
            coverage_ok = indexed + unindexed_budget >= exact_count
            if status == "green" and opt_ok and coverage_ok:
                consecutive_ready += 1
                if consecutive_ready >= needed_ready:
                    break
            else:
                consecutive_ready = 0
            if time.monotonic() >= deadline:
                raise VectorUnavailable(
                    f"Qdrant collection {collection!r} did not become green within "
                    f"{wait_timeout_seconds:.0f}s (last status={status!r}, indexed={indexed})"
                )
            await self._sleep(poll_interval_seconds)

        smoke_ok: bool | None = None
        if probe_vector is not None and exact_count > 0:
            answer = await self._transport.post_json(
                f"{self._path(collection)}/points/query",
                {"query": [float(v) for v in probe_vector], "limit": 1},
            )
            res_obj = answer.get("result")
            pts_raw = (
                cast("dict[str, Any]", res_obj).get("points") if isinstance(res_obj, dict) else None
            )
            smoke_ok = isinstance(pts_raw, list) and len(cast("list[object]", pts_raw)) > 0
            if not smoke_ok:
                raise VectorRejected(
                    f"Qdrant collection {collection!r} smoke query returned no points"
                )

        alias_target = await self._alias_target(contract.alias)
        opt_ok, opt_err = _parse_optimizer_status(latest.optimizer_status)
        return GenerationInspection(
            collection=collection,
            status=_normalize_status(latest.status),
            optimizer_ok=opt_ok,
            optimizer_error=opt_err,
            config_matches=not _config_differences(contract, latest.config),
            payload_indexes_ready=not _payload_index_differences(contract, latest.payload_schema),
            points_count=exact_count,
            indexed_vectors_count=latest.indexed_vectors_count,
            alias_target=alias_target,
            smoke_query_ok=smoke_ok,
        )

    async def inspect(
        self, collection: CollectionName, contract: VectorContract
    ) -> GenerationInspection | None:
        held = await self._describe(collection)
        if held is None:
            return None
        exact_count = await self._exact_count(collection)
        alias_target = await self._alias_target(contract.alias)
        opt_ok, opt_err = _parse_optimizer_status(held.optimizer_status)
        return GenerationInspection(
            collection=collection,
            status=_normalize_status(held.status),
            optimizer_ok=opt_ok,
            optimizer_error=opt_err,
            config_matches=not _config_differences(contract, held.config),
            payload_indexes_ready=not _payload_index_differences(contract, held.payload_schema),
            points_count=exact_count,
            indexed_vectors_count=held.indexed_vectors_count,
            alias_target=alias_target,
        )

    async def publish(self, alias: CollectionName, collection: CollectionName) -> None:
        """Atomically switch ``alias`` to ``collection`` via ``POST /collections/aliases``."""
        current = await self._alias_target(alias)
        if current == collection:
            return
        actions: list[dict[str, Any]] = []
        if current is not None:
            actions.append({"delete_alias": {"alias_name": alias}})
        actions.append({"create_alias": {"collection_name": collection, "alias_name": alias}})
        answer = await self._transport.post_json("/collections/aliases", {"actions": actions})
        if answer.get("result") is not True:
            # Reconcile before failing in case Qdrant applied the alias swap despite an odd reply.
            if await self._alias_target(alias) == collection:
                return
            raise VectorRejected(f"Qdrant did not acknowledge switching alias {alias!r}")

    async def create_snapshot(self, collection: CollectionName) -> SnapshotDescription:
        answer = await self._transport.post_json(
            f"{self._path(collection)}/snapshots?wait=true",
            {},
            read_timeout_seconds=self._transport.snapshot_timeout_seconds,
        )
        try:
            parsed = _SnapshotResponse.model_validate(answer).result
        except ValidationError:
            raise VectorRejected(
                f"Qdrant snapshot response for {collection!r} is malformed"
            ) from None
        return SnapshotDescription(
            name=parsed.name,
            size_bytes=parsed.size,
            checksum=parsed.checksum,
        )

    async def _describe(self, collection: CollectionName) -> _CollectionResult | None:
        try:
            answer = await self._transport.get_json(self._path(collection))
        except QdrantHttpError as exc:
            if exc.status == 404:
                return None
            raise
        try:
            return _CollectionResponse.model_validate(answer).result
        except ValidationError:
            raise VectorRejected(
                f"Qdrant collection description for {collection!r} is malformed"
            ) from None

    async def _require(self, collection: CollectionName) -> _CollectionResult:
        found = await self._describe(collection)
        if found is None:
            raise VectorRejected(f"Qdrant collection {collection!r} does not exist")
        return found

    async def _exact_count(self, collection: CollectionName) -> int:
        answer = await self._transport.post_json(
            f"{self._path(collection)}/points/count",
            {"exact": True},
            read_timeout_seconds=max(
                self._config.upsert_timeout_seconds, self._config.timeout_seconds
            ),
        )
        try:
            return _CountResponse.model_validate(answer).result.count
        except ValidationError:
            raise VectorRejected(
                f"Qdrant exact point count for {collection!r} is malformed"
            ) from None

    async def _alias_target(self, alias: CollectionName) -> CollectionName | None:
        answer = await self._transport.get_json("/aliases")
        try:
            entries = _AliasesResponse.model_validate(answer).result.aliases
        except ValidationError:
            raise VectorRejected("Qdrant /aliases response is malformed") from None
        matches = [entry.collection_name for entry in entries if entry.alias_name == alias]
        if len(matches) > 1:
            raise VectorRejected(f"Qdrant alias {alias!r} resolves to multiple collections")
        return matches[0] if matches else None

    async def _checked_put(self, path: str, payload: dict[str, Any] | bytes) -> None:
        answer = await self._transport.put_json(f"{path}?wait=true", payload)
        try:
            status = _UpdateResponse.model_validate(answer).result.status
        except ValidationError:
            status = "unknown"
        if status == "wait_timeout":
            raise VectorUnavailable(f"Qdrant PUT {path} timed out waiting to apply; rerun")
        if status != "completed":
            raise VectorBatchRefused(f"Qdrant PUT {path} ended as {status!r}, expected 'completed'")
