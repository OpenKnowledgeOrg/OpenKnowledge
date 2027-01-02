"""Domain models and pure vector transforms for immutable generation vector indexing."""

from __future__ import annotations

import math
from datetime import datetime
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from typing import Annotated, Any, Literal, Self
from uuid import UUID

import numpy as np
import numpy.typing as npt
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    NonNegativeInt,
    PositiveInt,
    StringConstraints,
    model_validator,
)

from openknowledge_contracts.datasets import ReleaseId
from openknowledge_contracts.vectors import TransformMode
from openknowledge_core.embedding_runs.models import (
    DiskSpace,
    PaperMetadataPayload,
    ScoredHit,
    VectorFilter,
)
from openknowledge_core.embedding_runs.shards import dequantize_int8, l2_normalize
from openknowledge_core.vectors.errors import VectorRejected

CollectionName = Annotated[str, StringConstraints(pattern=r"^[a-z0-9][a-z0-9_.-]{0,254}$")]
"""Lowercase collection or alias name accepted across Qdrant and compatible backends."""

type VectorArray = npt.NDArray[np.float32]
"""1D float32 vector array alias so adapters and pipelines need not import numpy directly."""

ABSTRACT_TEXT_SOURCES = frozenset({"s2_abstract", "openalex_abstract"})
"""Values of ``paper_vectors.text_source`` indicating the embedding included an abstract."""


class VectorCorpusSlice(BaseModel):
    """Part ``part`` of corpus IDs split into ``parts`` equal ranges, counting from 1."""

    model_config = ConfigDict(frozen=True)

    part: PositiveInt
    parts: PositiveInt

    @model_validator(mode="after")
    def _within(self) -> Self:
        if self.part > self.parts:
            raise ValueError("the part must not exceed the number of parts")
        return self

    def bounds(self, low: int, high: int) -> tuple[int, int]:
        if low > high:
            raise ValueError(f"the keys {low} to {high} are an empty range")
        span = high - low + 1
        start = low + span * (self.part - 1) // self.parts
        return start, low + span * self.part // self.parts - 1


class VectorRow(BaseModel):
    """One paper row streamed from GCS ``fp16`` shards or ClickHouse ``paper_vectors``."""

    model_config = ConfigDict(frozen=True, hide_input_in_errors=True)

    corpusid: Annotated[int, Field(ge=0, le=2**64 - 1)]
    is_deleted: bool = False
    paper_present: bool = True
    year: int | None = None
    citation_count: NonNegativeInt = 0
    is_open_access: bool = False
    text_source: str | None = None
    live_has_abstract: bool | None = None
    vector_fp16: tuple[float, ...] | None = None
    """Lossless fp16 vector values from GCS ``ok-emb-v1`` shards (preferred over int8)."""
    vector_int8: bytes | None = None
    scale: float | None = None

    def resolved_has_abstract(
        self, source: Literal["embedding_text_source", "live_paper_abstract_best"]
    ) -> bool:
        """Distinguish embedding-time abstract provenance from live ``paper_abstract_best``."""
        if source == "live_paper_abstract_best":
            if self.live_has_abstract is None:
                raise VectorRejected("live abstract metadata requires live_has_abstract")
            return self.live_has_abstract
        return self.text_source in ABSTRACT_TEXT_SOURCES


class VectorPoint(BaseModel):
    """One transformed unit-length vector point ready for backend write."""

    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)

    corpusid: Annotated[int, Field(ge=0, le=2**64 - 1)]
    vector: tuple[float, ...]
    payload: dict[str, Any] = Field(default_factory=dict)


class GenerationInspection(BaseModel):
    """Observed state of one physical collection generation from ``VectorSink.inspect``."""

    model_config = ConfigDict(frozen=True)

    collection: CollectionName
    status: Literal["green", "yellow", "grey", "red"]
    optimizer_ok: bool
    optimizer_error: str | None = None
    config_matches: bool = True
    payload_indexes_ready: bool = True
    points_count: NonNegativeInt | None = None
    indexed_vectors_count: NonNegativeInt | None = None
    alias_target: CollectionName | None = None
    smoke_query_ok: bool | None = None


class SnapshotDescription(BaseModel):
    """Metadata returned after creating a backend snapshot of a collection generation."""

    model_config = ConfigDict(frozen=True)

    name: str
    size_bytes: NonNegativeInt = 0
    checksum: str | None = None


class VectorShardReceipt(BaseModel):
    """Durable per-shard completion receipt written by each Cloud Batch worker to GCS."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    generation_id: str
    collection: CollectionName
    shard: NonNegativeInt
    vectors_generation: PositiveInt
    upserted: NonNegativeInt
    skipped_missing_metadata: NonNegativeInt = 0
    skipped_zero_vector: NonNegativeInt = 0
    completed_at: datetime


class VectorGenerationManifest(BaseModel):
    """Immutable generation manifest written to GCS so Batch workers receive exact pinned inputs."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    generation_id: str
    collection: CollectionName
    contract: dict[str, Any]
    papers_uuid: UUID
    papers_release: ReleaseId
    papers_block: NonNegativeInt
    vector_manifest: dict[int, dict[int, int]]
    vector_manifest_sha256: str
    metadata_prefix: str
    corpus_mean_key: str | None = None
    corpus_mean_sha256: str | None = None
    created_at: datetime

    def verify_receipt(self, shard: int, receipt: VectorShardReceipt) -> None:
        generation = self.expected_shard_generation(shard)
        accounted = (
            receipt.upserted + receipt.skipped_missing_metadata + receipt.skipped_zero_vector
        )
        if (
            receipt.generation_id != self.generation_id
            or receipt.collection != self.collection
            or receipt.shard != shard
            or receipt.vectors_generation != generation
            or accounted != self.vector_manifest[shard][generation]
        ):
            raise VectorRejected(f"shard {shard} receipt identity or row count differs from plan")

    def expected_shard_generation(self, shard: int) -> int:
        gens = self.vector_manifest.get(shard)
        if not gens or len(gens) != 1:
            raise VectorRejected(
                f"generation {self.generation_id!r} manifest has no unique generation "
                f"for shard {shard}"
            )
        return next(iter(gens))


def payload_dict(
    payload: PaperMetadataPayload, allowed_fields: frozenset[str] | None = None
) -> dict[str, Any]:
    """Serialize non-null payload fields, optionally restricted to a contract's schema."""
    raw = payload.model_dump(mode="json", exclude_none=True)
    # Strip empty tuple fields (e.g. Phase 2 fields/archetypes when not populated in Phase 1).
    compact = {key: value for key, value in raw.items() if value != []}
    if allowed_fields is None:
        return compact
    return {key: value for key, value in compact.items() if key in allowed_fields}


def corpus_mean_digest(mean: npt.NDArray[np.float32]) -> str:
    """Canonical SHA-256 over little-endian float32 bytes of a 1D corpus mean vector."""
    arr = np.asarray(mean, dtype="<f4")
    if arr.ndim != 1 or arr.size == 0:
        raise VectorRejected("corpus mean must be a non-empty 1D float32 vector")
    if not np.isfinite(arr).all():
        raise VectorRejected("corpus mean contains NaN or infinite values")
    return sha256(arr.tobytes()).hexdigest()


def load_corpus_mean_bytes(
    data: bytes, *, dim: int, expected_sha256: str | None = None
) -> npt.NDArray[np.float32]:
    """Decode an immutable ``.npy`` corpus-mean payload from bytes and verify dim & SHA-256."""
    try:
        loaded = np.load(BytesIO(data), allow_pickle=False)
    except (OSError, ValueError) as exc:
        raise VectorRejected(f"cannot decode corpus mean bytes: {exc}") from None
    arr = np.asarray(loaded, dtype=np.float32)
    if arr.shape != (dim,):
        raise VectorRejected(f"corpus mean shape {arr.shape} does not match dim {dim}")
    digest = corpus_mean_digest(arr)
    if expected_sha256 is not None and digest != expected_sha256:
        raise VectorRejected(
            f"corpus mean digest {digest} does not match expected {expected_sha256}"
        )
    return arr


def load_corpus_mean(
    path: Path, *, dim: int, expected_sha256: str | None = None
) -> npt.NDArray[np.float32]:
    """Load an immutable ``.npy`` corpus-mean vector and verify its dimension and digest."""
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise VectorRejected(f"cannot load corpus mean from {path}: {exc}") from None
    return load_corpus_mean_bytes(raw, dim=dim, expected_sha256=expected_sha256)


def transform_vector(
    raw: npt.NDArray[np.floating],
    *,
    dim: int,
    transform_mode: TransformMode = "raw",
    corpus_mean: npt.NDArray[np.float32] | None = None,
) -> npt.NDArray[np.float32] | None:
    """Normalize a raw vector to unit length, then optionally mean-center and re-normalize.

    Unit-normalizing *before* subtracting the unit corpus mean ensures high-norm raw outputs
    (e.g. Granite R2 norm ~30) are centered properly and matches query-time transformation.
    Returns ``None`` for an all-zero vector (or one equal to the corpus mean); raises
    ``VectorRejected`` for wrong dimension or non-finite values.
    """
    arr = np.asarray(raw, dtype=np.float32)
    if arr.shape != (dim,):
        raise VectorRejected(f"vector shape {arr.shape} does not match dim {dim}")
    if not np.isfinite(arr).all():
        raise VectorRejected("vector contains NaN or infinite values")
    unit = l2_normalize(arr.reshape(1, dim))[0]
    if not np.any(unit):
        return None
    if transform_mode == "corpus_centered":
        if corpus_mean is None:
            raise VectorRejected("corpus_centered transform requires a corpus_mean vector")
        mean = np.asarray(corpus_mean, dtype=np.float32)
        if mean.shape != (dim,):
            raise VectorRejected(f"corpus mean shape {mean.shape} does not match dim {dim}")
        if not np.isfinite(mean).all():
            raise VectorRejected("corpus mean contains NaN or infinite values")
        centered = l2_normalize((unit - mean).reshape(1, dim))[0]
        if not np.any(centered):
            return None
        return centered
    return unit


def decode_and_transform_int8(
    vector_int8: bytes,
    scale: float,
    *,
    dim: int,
    transform_mode: TransformMode = "raw",
    corpus_mean: npt.NDArray[np.float32] | None = None,
) -> tuple[float, ...] | None:
    """Decode ClickHouse ``FixedString(dim)`` int8 + scale and apply the contract transform."""
    if len(vector_int8) != dim:
        raise VectorRejected(f"expected {dim} int8 bytes, got {len(vector_int8)}")
    if not math.isfinite(scale) or scale <= 0:
        raise VectorRejected(f"vector scale must be positive and finite, got {scale}")
    quantized = np.frombuffer(vector_int8, dtype=np.int8).reshape(1, dim)
    dequantized = dequantize_int8(quantized, np.array([scale], dtype=np.float32))[0]
    transformed = transform_vector(
        dequantized, dim=dim, transform_mode=transform_mode, corpus_mean=corpus_mean
    )
    if transformed is None:
        return None
    return tuple(float(value) for value in transformed.tolist())


__all__ = [
    "ABSTRACT_TEXT_SOURCES",
    "CollectionName",
    "DiskSpace",
    "GenerationInspection",
    "PaperMetadataPayload",
    "ScoredHit",
    "SnapshotDescription",
    "VectorCorpusSlice",
    "VectorArray",
    "VectorFilter",
    "VectorGenerationManifest",
    "VectorPoint",
    "VectorRow",
    "VectorShardReceipt",
    "corpus_mean_digest",
    "decode_and_transform_int8",
    "load_corpus_mean",
    "load_corpus_mean_bytes",
    "payload_dict",
    "transform_vector",
]
