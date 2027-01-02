"""Inputs and results of the immutable vector generation indexing and Batch use cases."""

from __future__ import annotations

from typing import Self
from uuid import UUID, uuid4

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    NonNegativeInt,
    PositiveFloat,
    PositiveInt,
    model_validator,
)

from openknowledge_contracts.manifests import BucketName, ImageDigest
from openknowledge_core.embedding_runs.models import RunId
from openknowledge_core.vectors.models import CollectionName, VectorCorpusSlice, VectorShardReceipt


class IndexVectors(BaseModel):
    """Write one corpus ID slice of an immutable generation base build into ``collection``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    collection: CollectionName
    generation_id: str
    part: PositiveInt
    parts: PositiveInt
    bounds: tuple[int, int] | None = None
    corpus_mean_sha256: str | None = None

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if self.part > self.parts:
            raise ValueError("the part must not exceed the number of parts")
        return self

    @property
    def corpus_slice(self) -> VectorCorpusSlice:
        return VectorCorpusSlice(part=self.part, parts=self.parts)


class IndexVectorsResult(BaseModel):
    """Summary of one completed generation indexing part."""

    model_config = ConfigDict(frozen=True)

    collection: CollectionName
    generation_id: str
    part: PositiveInt
    parts: PositiveInt
    created: bool
    upserted: NonNegativeInt
    skipped_missing_vector: NonNegativeInt = 0
    skipped_deleted_paper: NonNegativeInt = 0
    requests: NonNegativeInt


class LoadVectorShard(BaseModel):
    """Load one pinned lossless GCS ``fp16`` shard using the immutable generation manifest."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    collection: CollectionName
    generation_id: str
    embedding_run: RunId
    curated_bucket: BucketName
    artifacts_prefix: str
    shard: NonNegativeInt
    expected_vectors_generation: PositiveInt | None = None
    corpus_mean_sha256: str | None = None


class LoadVectorShardResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    collection: CollectionName
    generation_id: str
    shard: NonNegativeInt
    vectors_generation: PositiveInt
    upserted: NonNegativeInt
    skipped_missing_metadata: NonNegativeInt = 0
    skipped_zero_vector: NonNegativeInt = 0
    requests: NonNegativeInt

    @classmethod
    def from_receipt(cls, receipt: VectorShardReceipt, *, requests: int) -> Self:
        return cls(
            collection=receipt.collection,
            generation_id=receipt.generation_id,
            shard=receipt.shard,
            vectors_generation=receipt.vectors_generation,
            upserted=receipt.upserted,
            skipped_missing_metadata=receipt.skipped_missing_metadata,
            skipped_zero_vector=receipt.skipped_zero_vector,
            requests=requests,
        )


class VectorLoadJob(BaseModel):
    """Cloud Batch job loading pinned lossless ``fp16`` shards from a generation manifest."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    collection: CollectionName
    generation_id: str
    embedding_run: RunId
    curated_bucket: BucketName
    artifacts_prefix: str
    shards: tuple[NonNegativeInt, ...] = Field(min_length=1)
    image_digest: ImageDigest
    qdrant_url: str
    operation_id: UUID = Field(default_factory=uuid4)


class FinalizeVectorGeneration(BaseModel):
    """Finalize a bulk-loaded generation: build indexes, wait for health, verify counts."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    collection: CollectionName
    expected_points: NonNegativeInt | None = None
    poll_interval_seconds: PositiveFloat = 5.0
    wait_timeout_seconds: PositiveFloat = 3600.0


class FinalizeVectorGenerationResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    collection: CollectionName
    status: str
    points_count: NonNegativeInt | None = None
    indexed_vectors_count: NonNegativeInt | None = None
    smoke_query_ok: bool | None = None


class SnapshotVectorGeneration(BaseModel):
    """Create a backend snapshot of ``collection``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    collection: CollectionName


class SnapshotVectorGenerationResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    collection: CollectionName
    snapshot_name: str
    size_bytes: NonNegativeInt = 0
    checksum: str | None = None
