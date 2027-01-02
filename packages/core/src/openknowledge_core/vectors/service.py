"""Immutable vector generation indexing: GCS fp16 shards, finalize, publish, and snapshots."""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import aclosing
from datetime import UTC, datetime
from typing import Any, cast

import numpy as np
import numpy.typing as npt
import pyarrow as pa
import pyarrow.parquet as pq

from openknowledge_contracts.vectors import PAPERS_VECTORS, VectorContract
from openknowledge_core.embedding_runs.models import PaperMetadataPayload, RunConfig
from openknowledge_core.vectors.commands import (
    FinalizeVectorGeneration,
    FinalizeVectorGenerationResult,
    IndexVectors,
    IndexVectorsResult,
    LoadVectorShard,
    LoadVectorShardResult,
    SnapshotVectorGeneration,
    SnapshotVectorGenerationResult,
)
from openknowledge_core.vectors.errors import VectorRejected
from openknowledge_core.vectors.models import (
    ABSTRACT_TEXT_SOURCES,
    CollectionName,
    GenerationInspection,
    VectorGenerationManifest,
    VectorPoint,
    VectorRow,
    VectorShardReceipt,
    corpus_mean_digest,
    decode_and_transform_int8,
    load_corpus_mean_bytes,
    payload_dict,
    transform_vector,
)
from openknowledge_core.vectors.ports import (
    VectorShardReader,
    VectorSink,
    VectorSnapshotStore,
    VectorSource,
)
from openknowledge_core.vectors.progress import verify_generation_manifest

DEFAULT_BATCH_SIZE = 512
"""Points per upsert request; 512 x 768d compact JSON is ~8 MiB, well under 32 MiB."""
DEFAULT_MAX_BATCH_BYTES = 16 * 1024 * 1024
"""Estimated JSON payload cap per upsert batch, keeping safe headroom under Qdrant's 32 MiB cap."""
_BYTES_PER_FLOAT_JSON = 18


def row_to_point(
    row: VectorRow,
    *,
    contract: VectorContract,
    corpus_mean: npt.NDArray[np.float32] | None = None,
) -> tuple[str, VectorPoint | None]:
    """Convert one base-pass row (fp16 preferred, int8 fallback) to an upsert point or skip."""
    if not row.paper_present or row.is_deleted:
        return "deleted_paper", None
    vector: tuple[float, ...] | None
    if row.vector_fp16 is not None:
        transformed = transform_vector(
            np.asarray(row.vector_fp16, dtype=np.float32),
            dim=contract.dim,
            transform_mode=contract.transform_mode,
            corpus_mean=corpus_mean,
        )
        vector = None if transformed is None else tuple(float(v) for v in transformed.tolist())
    elif row.vector_int8 is not None and row.scale is not None:
        vector = decode_and_transform_int8(
            row.vector_int8,
            row.scale,
            dim=contract.dim,
            transform_mode=contract.transform_mode,
            corpus_mean=corpus_mean,
        )
    else:
        return "missing_vector", None
    if vector is None:
        return "missing_vector", None
    meta = PaperMetadataPayload(
        year=row.year,
        citation_count=row.citation_count,
        is_open_access=row.is_open_access,
        has_abstract=row.resolved_has_abstract(contract.has_abstract_source),
    )
    point = VectorPoint(
        corpusid=row.corpusid,
        vector=vector,
        payload=payload_dict(meta, contract.payload_field_names),
    )
    return "upsert", point


def _parse_metadata_parquet(
    raw_bytes: bytes, *, expected: VectorGenerationManifest, shard: int, width: int
) -> dict[int, dict[str, Any]]:
    """Verify the metadata shard’s source identity and corpus ID bounds."""
    try:
        table = pq.read_table(pa.BufferReader(raw_bytes))  # pyright: ignore[reportUnknownMemberType]
    except (OSError, ValueError, pa.ArrowException) as exc:
        raise VectorRejected(f"invalid metadata Parquet shard: {exc}") from None
    required = {"corpusid", "year", "citation_count", "is_open_access"}
    live = expected.contract.get("has_abstract_source") == "live_paper_abstract_best"
    if live:
        required.add("live_has_abstract")
    missing = required - set(table.column_names)
    if missing:
        raise VectorRejected(f"metadata Parquet lacks required columns: {sorted(missing)}")
    if live and table["live_has_abstract"].null_count:
        raise VectorRejected("metadata Parquet contains null live_has_abstract values")
    tags = table.schema.metadata or {}
    if (
        tags.get(b"low") != str(shard * width).encode()
        or tags.get(b"high") != str((shard + 1) * width - 1).encode()
    ):
        raise VectorRejected(f"metadata Parquet range does not match shard {shard}")
    for key, value in (
        ("papers_uuid", expected.papers_uuid),
        ("papers_release", expected.papers_release),
        ("papers_block", expected.papers_block),
    ):
        if tags.get(key.encode()) != str(value).encode():
            raise VectorRejected(f"metadata Parquet {key} does not match {value}")
    meta_by_id: dict[int, dict[str, Any]] = {}
    for row in table.to_pylist():
        meta_by_id[int(row["corpusid"])] = row
    return meta_by_id


def _verify_shard_header(schema: pa.Schema, config: RunConfig, shard: int) -> None:
    tags = schema.metadata or {}
    for key, wanted in (("run", config.run), ("config_sha256", config.sha256)):
        found = tags.get(key.encode())
        if found != wanted.encode():
            actual = "missing" if found is None else found.decode(errors="replace")
            raise VectorRejected(f"shard {shard} tag {key} is {actual!r}, expected {wanted!r}")
    if "vector_fp16" not in schema.names:
        raise VectorRejected(f"shard {shard} lacks lossless vector_fp16 column")


class VectorIndexService:
    """Backend-agnostic immutable generation indexing service."""

    def __init__(
        self,
        *,
        sink: VectorSink,
        source: VectorSource | None = None,
        shard_reader: VectorShardReader | None = None,
        contract: VectorContract = PAPERS_VECTORS,
        corpus_mean: npt.NDArray[np.float32] | None = None,
        snapshots: VectorSnapshotStore | None = None,
        batch_size: int = DEFAULT_BATCH_SIZE,
        max_batch_bytes: int = DEFAULT_MAX_BATCH_BYTES,
    ) -> None:
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1")
        if max_batch_bytes < 1024:
            raise ValueError("max_batch_bytes must be at least 1024")
        if contract.transform_mode == "corpus_centered":
            if corpus_mean is None:
                raise VectorRejected(
                    f"{contract.name}: corpus_centered contract requires a loaded corpus_mean"
                )
            digest = corpus_mean_digest(corpus_mean)
            if digest != contract.corpus_mean_sha256:
                raise VectorRejected(
                    f"{contract.name}: corpus_mean digest {digest} does not match contract "
                    f"{contract.corpus_mean_sha256}"
                )
        self._source = source
        self._shard_reader = shard_reader
        self._sink = sink
        self._contract = contract
        self._corpus_mean = corpus_mean
        self._snapshots = snapshots
        self._batch_size = batch_size
        self._max_batch_bytes = max_batch_bytes

    @property
    def contract(self) -> VectorContract:
        return self._contract

    async def prepare(self, collection: CollectionName) -> bool:
        """Idempotently prepare ``collection`` (schema + payload indexes before bulk load)."""
        return await self._sink.prepare_generation(collection, self._contract)

    async def load_shard(self, command: LoadVectorShard) -> LoadVectorShardResult:
        """Load one pinned lossless GCS ``fp16`` shard using the immutable generation manifest.

        Reads the submitted ``plan.json`` manifest from GCS to recover the exact ``VectorContract``,
        pinned shard ``vectors_generation``, ``papers_uuid``, and optional ``corpus_mean`` artifact,
        upserts bounded batches to the sink, and writes a durable ``VectorShardReceipt`` on success.
        """
        if self._shard_reader is None:
            raise VectorRejected("no shard_reader is configured for GCS fp16 shard loading")
        manifest = await self._shard_reader.read_generation_manifest(
            command.curated_bucket, command.artifacts_prefix, command.generation_id
        )
        config = await self._shard_reader.run_config(command.embedding_run)
        contract = verify_generation_manifest(
            manifest,
            generation_id=command.generation_id,
            collection=command.collection,
            run_config_sha256=config.sha256,
            artifacts_prefix=command.artifacts_prefix,
        )
        if command.embedding_run != contract.embedding_run:
            raise VectorRejected(
                f"command embedding_run {command.embedding_run!r} does not match "
                f"manifest contract {contract.embedding_run!r}"
            )
        if (
            command.corpus_mean_sha256 is not None
            and command.corpus_mean_sha256 != contract.corpus_mean_sha256
        ):
            raise VectorRejected(
                f"command corpus_mean_sha256 {command.corpus_mean_sha256!r} does not match "
                f"manifest contract {contract.corpus_mean_sha256!r}"
            )
        pinned_gen = manifest.expected_shard_generation(command.shard)
        if (
            command.expected_vectors_generation is not None
            and command.expected_vectors_generation != pinned_gen
        ):
            raise VectorRejected(
                f"command expected_vectors_generation {command.expected_vectors_generation} "
                f"does not match manifest pinned generation {pinned_gen}"
            )
        # A preempted task may already have committed its create-only receipt.
        # Verify it before retrying any writes, even when the collection has since settled.
        existing = await self._shard_reader.read_shard_receipt(
            command.curated_bucket, command.artifacts_prefix, command.generation_id, command.shard
        )
        if existing is not None:
            manifest.verify_receipt(command.shard, existing)
            return LoadVectorShardResult.from_receipt(existing, requests=0)

        corpus_mean = self._corpus_mean
        if contract.transform_mode == "corpus_centered":
            if corpus_mean is None:
                if not manifest.corpus_mean_key:
                    raise VectorRejected(
                        f"manifest {manifest.generation_id!r} uses corpus_centered mode "
                        "without corpus_mean_key"
                    )
                mean_bytes = await self._shard_reader.read_bytes(
                    command.curated_bucket, manifest.corpus_mean_key
                )
                corpus_mean = load_corpus_mean_bytes(
                    mean_bytes,
                    dim=contract.dim,
                    expected_sha256=contract.corpus_mean_sha256,
                )
            elif corpus_mean_digest(corpus_mean) != contract.corpus_mean_sha256:
                raise VectorRejected("loaded corpus_mean digest does not match manifest contract")

        raw_shard, gcs_gen = await self._shard_reader.read_shard_bytes(
            command.curated_bucket,
            contract.embedding_run,
            command.shard,
            expected_generation=pinned_gen,
        )
        if gcs_gen != pinned_gen:
            raise VectorRejected(
                f"shard {command.shard} GCS generation {gcs_gen} does not match pinned {pinned_gen}"
            )
        meta_bytes = await self._shard_reader.read_metadata_parquet(
            command.curated_bucket, manifest.metadata_prefix, command.shard
        )
        meta_by_id = _parse_metadata_parquet(
            meta_bytes,
            expected=manifest,
            shard=command.shard,
            width=config.shard_width,
        )

        await self._sink.prepare_generation(command.collection, contract)

        upserted = skipped_meta = skipped_zero = requests = 0
        batch: list[VectorPoint] = []
        est_bytes = 0
        point_est_bytes = contract.dim * _BYTES_PER_FLOAT_JSON + 256

        try:
            parquet = pq.ParquetFile(pa.BufferReader(raw_shard))
            _verify_shard_header(parquet.schema_arrow, config, command.shard)
            if parquet.metadata.num_rows != manifest.vector_manifest[command.shard][pinned_gen]:
                raise VectorRejected(f"shard {command.shard} row count differs from plan")
            for piece in parquet.iter_batches(  # pyright: ignore[reportUnknownMemberType]
                batch_size=2_000, columns=["corpusid", "text_source", "vector_fp16"]
            ):
                ids = cast("list[int]", piece.column("corpusid").to_pylist())
                sources = cast("list[str]", piece.column("text_source").to_pylist())
                vec_col = cast("pa.Array[Any]", piece.column("vector_fp16"))
                flat = cast("pa.Array[Any]", vec_col.flatten())  # pyright: ignore[reportAttributeAccessIssue, reportUnknownMemberType]
                if vec_col.null_count or flat.null_count:
                    raise VectorRejected(f"shard {command.shard} contains null vector values")
                matrix = flat.to_numpy(zero_copy_only=False).reshape(piece.num_rows, contract.dim)
                for row_idx, (cid_obj, text_src_obj) in enumerate(zip(ids, sources, strict=True)):
                    cid = int(cid_obj)
                    meta_row = meta_by_id.get(cid)
                    if meta_row is None or bool(meta_row.get("is_deleted", False)):
                        skipped_meta += 1
                        continue
                    transformed = transform_vector(
                        matrix[row_idx].astype(np.float32),
                        dim=contract.dim,
                        transform_mode=contract.transform_mode,
                        corpus_mean=corpus_mean,
                    )
                    if transformed is None:
                        skipped_zero += 1
                        continue
                    if contract.has_abstract_source == "live_paper_abstract_best":
                        has_abs = bool(meta_row["live_has_abstract"])
                    else:
                        has_abs = str(text_src_obj) in ABSTRACT_TEXT_SOURCES
                    year_raw = meta_row.get("year")
                    cit_raw = meta_row.get("citation_count")
                    payload = payload_dict(
                        PaperMetadataPayload(
                            year=int(year_raw) if year_raw is not None else None,
                            citation_count=int(cit_raw) if cit_raw is not None else 0,
                            is_open_access=bool(meta_row.get("is_open_access", False)),
                            has_abstract=has_abs,
                        ),
                        contract.payload_field_names,
                    )
                    batch.append(
                        VectorPoint(
                            corpusid=cid,
                            vector=tuple(float(v) for v in transformed.tolist()),
                            payload=payload,
                        )
                    )
                    est_bytes += point_est_bytes
                    if len(batch) >= self._batch_size or est_bytes >= self._max_batch_bytes:
                        await self._sink.write_batch(command.collection, batch)
                        upserted += len(batch)
                        requests += 1
                        batch, est_bytes = [], 0
        except VectorRejected:
            raise
        except (OSError, ValueError, KeyError, pa.ArrowException) as exc:
            raise VectorRejected(f"shard {command.shard} cannot be read: {exc}") from None

        if batch:
            await self._sink.write_batch(command.collection, batch)
            upserted += len(batch)
            requests += 1

        receipt = VectorShardReceipt(
            generation_id=command.generation_id,
            collection=command.collection,
            shard=command.shard,
            vectors_generation=gcs_gen,
            upserted=upserted,
            skipped_missing_metadata=skipped_meta,
            skipped_zero_vector=skipped_zero,
            completed_at=datetime.now(UTC),
        )
        await self._shard_reader.write_shard_receipt(
            command.curated_bucket, command.artifacts_prefix, receipt
        )
        return LoadVectorShardResult.from_receipt(receipt, requests=requests)

    async def index(self, command: IndexVectors) -> IndexVectorsResult:
        """Stream one corpus ID slice from ``VectorSource`` and flush bounded point batches."""
        if self._source is None:
            raise VectorRejected("no streaming VectorSource is configured")
        if self._contract.has_abstract_source == "live_paper_abstract_best":
            raise VectorRejected(
                "streaming indexing uses embedding-time abstracts. "
                "Use a metadata export and shard loading for live abstracts."
            )
        if command.corpus_mean_sha256 != self._contract.corpus_mean_sha256:
            raise VectorRejected(
                f"command corpus_mean_sha256 {command.corpus_mean_sha256!r} does not match "
                f"contract {self._contract.corpus_mean_sha256!r}"
            )
        bounds = command.bounds or await self._source.bounds(self._contract.embedding_run)
        low, high = command.corpus_slice.bounds(*bounds)
        rows = await self._source.base(self._contract.embedding_run, low, high)
        created = await self.prepare(command.collection)

        upserted = skipped_missing = skipped_deleted = requests = 0
        batch: list[VectorPoint] = []
        est_bytes = 0
        point_est_bytes = self._contract.dim * _BYTES_PER_FLOAT_JSON + 256

        async with aclosing(rows):
            async for row in rows:
                kind, point = row_to_point(
                    row, contract=self._contract, corpus_mean=self._corpus_mean
                )
                if kind == "upsert":
                    assert point is not None
                    batch.append(point)
                    est_bytes += point_est_bytes
                    if len(batch) >= self._batch_size or est_bytes >= self._max_batch_bytes:
                        await self._sink.write_batch(command.collection, batch)
                        upserted += len(batch)
                        requests += 1
                        batch, est_bytes = [], 0
                elif kind == "missing_vector":
                    skipped_missing += 1
                elif kind == "deleted_paper":
                    skipped_deleted += 1

        if batch:
            await self._sink.write_batch(command.collection, batch)
            upserted += len(batch)
            requests += 1

        return IndexVectorsResult(
            collection=command.collection,
            generation_id=command.generation_id,
            part=command.part,
            parts=command.parts,
            created=created,
            upserted=upserted,
            skipped_missing_vector=skipped_missing,
            skipped_deleted_paper=skipped_deleted,
            requests=requests,
        )

    async def finalize(
        self,
        command: FinalizeVectorGeneration,
        *,
        probe_vector: Sequence[float] | None = None,
    ) -> FinalizeVectorGenerationResult:
        """Enable indexing, wait for optimization, and verify exact point counts & smoke probe."""
        inspection = await self._sink.finalize(
            command.collection,
            self._contract,
            expected_points=command.expected_points,
            probe_vector=probe_vector,
            poll_interval_seconds=command.poll_interval_seconds,
            wait_timeout_seconds=command.wait_timeout_seconds,
        )
        return FinalizeVectorGenerationResult(
            collection=inspection.collection,
            status=inspection.status,
            points_count=inspection.points_count,
            indexed_vectors_count=inspection.indexed_vectors_count,
            smoke_query_ok=inspection.smoke_query_ok,
        )

    async def inspect(self, collection: CollectionName) -> GenerationInspection | None:
        return await self._sink.inspect(collection, self._contract)

    async def publish(
        self,
        alias: CollectionName,
        collection: CollectionName,
        *,
        expected_points: int,
    ) -> GenerationInspection:
        """Verify ``collection`` is healthy, matching, and populated before switching ``alias``."""
        found = await self._sink.inspect(collection, self._contract)
        if found is None:
            raise VectorRejected(f"cannot publish missing collection {collection!r}")
        if not found.config_matches or not found.payload_indexes_ready:
            raise VectorRejected(
                f"collection {collection!r} does not match contract config or payload indexes"
            )
        if found.status != "green" or not found.optimizer_ok:
            raise VectorRejected(
                f"collection {collection!r} is not green/healthy (status={found.status!r}, "
                f"optimizer_ok={found.optimizer_ok})"
            )
        if expected_points < 1 or found.points_count != expected_points:
            raise VectorRejected(
                f"collection {collection!r} holds {found.points_count} points, "
                f"expected exactly {expected_points}"
            )
        await self._sink.publish(alias, collection)
        return found

    async def snapshot(self, command: SnapshotVectorGeneration) -> SnapshotVectorGenerationResult:
        if self._snapshots is None:
            raise VectorRejected("no snapshot store is configured for this vector service")
        description = await self._snapshots.create_snapshot(command.collection)
        return SnapshotVectorGenerationResult(
            collection=command.collection,
            snapshot_name=description.name,
            size_bytes=description.size_bytes,
            checksum=description.checksum,
        )
