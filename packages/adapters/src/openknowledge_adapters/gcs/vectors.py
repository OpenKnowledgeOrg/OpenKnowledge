"""GCS adapter for pinned ``fp16`` shards, generation manifests, metadata, and shard receipts."""

from __future__ import annotations

from pydantic import ValidationError

from openknowledge_adapters.gcs.shard_reader import GCSShardByteSource
from openknowledge_contracts.manifests import ObjectPath
from openknowledge_core.embedding_runs.models import RUNS, RunConfig
from openknowledge_core.ingestion.ports import ArtifactStore
from openknowledge_core.vectors.errors import VectorRejected
from openknowledge_core.vectors.models import VectorGenerationManifest, VectorShardReceipt


def _join_prefix(prefix: str, tail: str) -> str:
    clean = prefix.strip("/")
    return f"{clean}/{tail}" if clean else tail


class GcsVectorShardReader:
    """Implements ``VectorShardReader`` over an already-opened ``ArtifactStore``."""

    def __init__(self, store: ArtifactStore) -> None:
        self._store = store
        self._bytes = GCSShardByteSource(store)

    async def read_shard_bytes(
        self,
        bucket: str,
        run: str,
        shard: int,
        *,
        expected_generation: int | None = None,
    ) -> tuple[bytes, int]:
        path = ObjectPath(
            bucket=bucket,
            name=f"embeddings/{run}/vectors/shard-{shard:06d}.parquet",
        )
        if expected_generation is not None:
            data = await self._bytes.read_shard(path, expected_generation)
            return data, expected_generation
        generation = await self._bytes.generation(path)
        if generation is None:
            raise VectorRejected(f"vector shard {path} does not exist in GCS")
        return await self._bytes.read_shard(path, generation), generation

    async def read_metadata_parquet(self, bucket: str, prefix: str, shard: int) -> bytes:
        path = ObjectPath(bucket=bucket, name=_join_prefix(prefix, f"shard-{shard:06d}.parquet"))
        generation = await self._bytes.generation(path)
        if generation is None:
            raise VectorRejected(f"exported metadata shard {path} does not exist in GCS")
        return await self._bytes.read_shard(path, generation)

    async def metadata_exists(self, bucket: str, prefix: str, shard: int) -> bool:
        path = ObjectPath(bucket=bucket, name=_join_prefix(prefix, f"shard-{shard:06d}.parquet"))
        return (await self._bytes.generation(path)) is not None

    async def read_bytes(self, bucket: str, name: str) -> bytes:
        path = ObjectPath(bucket=bucket, name=name.lstrip("/"))
        generation = await self._bytes.generation(path)
        if generation is None:
            raise VectorRejected(f"GCS artifact {path} does not exist")
        return await self._bytes.read_shard(path, generation)

    async def write_generation_manifest(
        self, bucket: str, artifacts_prefix: str, manifest: VectorGenerationManifest
    ) -> None:
        path = ObjectPath(
            bucket=bucket,
            name=_join_prefix(artifacts_prefix, f"{manifest.generation_id}/plan.json"),
        )
        created = await self._store.create(
            path,
            manifest.model_dump_json().encode("utf-8"),
            content_type="application/json",
        )
        if created is None:
            current = await self.read_generation_manifest(
                bucket, artifacts_prefix, manifest.generation_id
            )
            if current.model_copy(update={"created_at": manifest.created_at}) != manifest:
                raise VectorRejected(
                    f"existing generation manifest at {path} differs from planned manifest"
                )

    async def read_generation_manifest(
        self, bucket: str, artifacts_prefix: str, generation_id: str
    ) -> VectorGenerationManifest:
        path = ObjectPath(
            bucket=bucket,
            name=_join_prefix(artifacts_prefix, f"{generation_id}/plan.json"),
        )
        raw = await self.read_bytes(bucket, path.name)
        try:
            return VectorGenerationManifest.model_validate_json(raw)
        except ValidationError as exc:
            raise VectorRejected(f"malformed generation manifest at {path}: {exc}") from None

    async def write_shard_receipt(
        self, bucket: str, artifacts_prefix: str, receipt: VectorShardReceipt
    ) -> None:
        path = ObjectPath(
            bucket=bucket,
            name=_join_prefix(
                artifacts_prefix,
                f"{receipt.generation_id}/shards/shard-{receipt.shard:06d}.receipt.json",
            ),
        )
        created = await self._store.create(
            path,
            receipt.model_dump_json().encode("utf-8"),
            content_type="application/json",
        )

        if created is None:
            current = await self.read_shard_receipt(
                bucket, artifacts_prefix, receipt.generation_id, receipt.shard
            )
            if (
                current is None
                or current.model_copy(update={"completed_at": receipt.completed_at}) != receipt
            ):
                raise VectorRejected(f"conflicting shard receipt at {path}")

    async def read_shard_receipt(
        self, bucket: str, artifacts_prefix: str, generation_id: str, shard: int
    ) -> VectorShardReceipt | None:
        path = ObjectPath(
            bucket=bucket,
            name=_join_prefix(
                artifacts_prefix, f"{generation_id}/shards/shard-{shard:06d}.receipt.json"
            ),
        )
        generation = await self._bytes.generation(path)
        if generation is None:
            return None
        raw = await self._bytes.read_shard(path, generation)
        try:
            return VectorShardReceipt.model_validate_json(raw)
        except ValidationError as exc:
            raise VectorRejected(f"malformed shard receipt at {path}: {exc}") from None

    async def run_config(self, run: str) -> RunConfig:
        config = RUNS.get(run)
        if config is None:
            raise VectorRejected(f"unknown embedding run {run!r}")
        return config
