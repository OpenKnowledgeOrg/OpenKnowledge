"""Thin Prefect orchestration for immutable vector generation builds via Cloud Batch.

Control-VM flows never stream 242M vectors themselves and never hold an admission slot across a
multi-hour Batch run, Qdrant HNSW optimization, or snapshot:
- ``submit_vector_generation`` acquires admission briefly to validate ClickHouse state, check
  exported metadata shards, write the immutable ``plan.json`` manifest (full contract + pinned
  shard generations + corpus mean key) to GCS, prepare the Qdrant collection (schema + payload
  indexes before bulk load), record a ``started`` receipt, and submit Cloud Batch for only the
  shards that do not yet have a durable GCS shard receipt.
- ``reconcile_vector_generation`` verifies zero active Batch jobs and complete GCS shard receipts
  matching every pinned shard generation, sums exact ``upserted`` points, runs BOTH ``finalize()``
  (with exact count check + unit smoke probe) AND optional ``snapshot()`` **outside** the admission
  slot, then briefly acquires admission to verify no source/contract drift, publish the alias, and
  record the ``complete`` receipt with the pinned manifest.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Sequence
from contextlib import AbstractAsyncContextManager
from datetime import UTC, datetime
from typing import Literal

from prefect import get_run_logger
from pydantic import BaseModel

from openknowledge_contracts.manifests import BucketName, ImageDigest
from openknowledge_contracts.vectors import physical_fingerprint, semantic_fingerprint
from openknowledge_core.embedding_runs.models import ValidationReport
from openknowledge_core.vectors import (
    FinalizeVectorGeneration,
    SnapshotVectorGeneration,
    VectorBatchJobs,
    VectorGenerationManifest,
    VectorGenerationPass,
    VectorIndexed,
    VectorIndexedProgress,
    VectorIndexService,
    VectorLoadJob,
    VectorRejected,
    VectorShardReader,
    manifest_digest,
    plan_vector_generation,
)
from openknowledge_core.vectors.progress import verify_generation_manifest


class VectorIndexResult(BaseModel):
    outcome: str
    collection: str | None = None
    generation_id: str | None = None
    batch_job: str | None = None
    snapshot_name: str | None = None
    expected_points: int | None = None


def _default_probe_vector(dim: int) -> tuple[float, ...]:
    """Deterministic unit-length smoke-test vector for post-finalization query verification."""
    return (1.0, *([0.0] * (dim - 1)))


def _metadata_prefix(artifacts_prefix: str, generation_id: str) -> str:
    clean = artifacts_prefix.strip("/")
    return f"{clean}/{generation_id}/metadata" if clean else f"{generation_id}/metadata"


async def submit_vector_generation(
    service: VectorIndexService,
    progress: VectorIndexedProgress,
    jobs: VectorBatchJobs,
    shard_reader: VectorShardReader,
    *,
    execution: Callable[[Literal["read", "write"]], AbstractAsyncContextManager[None]],
    curated_bucket: BucketName,
    artifacts_prefix: str,
    image_digest: ImageDigest,
    qdrant_url: str,
    corpus_mean_key: str | None = None,
    validation_report: ValidationReport | None = None,
    min_expected_vectors: int | None = None,
    required_free_bytes: int | None = None,
    export_metadata: Callable[[VectorGenerationManifest, int], Awaitable[None]] | None = None,
    target_free_bytes: int | None = None,
    only_shard: int | None = None,
) -> VectorIndexResult:
    """Thin control-VM flow: plan, write pinned GCS manifest, prepare Qdrant, submit Batch."""
    contract = service.contract
    async with execution("read"):
        state = await progress.state(contract.embedding_run)
        if target_free_bytes is not None:
            state = state.model_copy(update={"target_free_bytes": target_free_bytes})
        receipts = await progress.receipts()
        decision = plan_vector_generation(
            state,
            receipts,
            contract=contract,
            parts=max(1, len(state.vector_manifest)),
            validation_report=validation_report,
            min_expected_vectors=min_expected_vectors,
            required_free_bytes=required_free_bytes,
        )
        get_run_logger().info("Vector index plan: %s", decision.reason)
        plan = decision.plan
        if plan is None:
            raise VectorRejected(decision.reason)
        active = await jobs.active_vector_jobs(plan.collection)
        if active:
            raise VectorRejected(
                f"active Batch vector load job(s) already running for {plan.collection!r}: "
                f"{', '.join(active)}"
            )

        meta_prefix = _metadata_prefix(artifacts_prefix, plan.generation_id)
        all_shards = sorted(state.vector_manifest)
        if only_shard is not None and only_shard not in state.vector_manifest:
            raise VectorRejected(f"shard {only_shard} is absent from the vector manifest")

        if contract.transform_mode == "corpus_centered" and not corpus_mean_key:
            raise VectorRejected(
                "corpus_centered mode requires corpus_mean_key in GCS so Batch workers can "
                "download and verify the corpus mean"
            )

        gen_manifest = VectorGenerationManifest(
            generation_id=plan.generation_id,
            collection=plan.collection,
            contract=contract.to_dict(),
            papers_uuid=plan.papers_uuid,
            papers_release=plan.papers_release,
            papers_block=plan.papers_block,
            vector_manifest=state.vector_manifest,
            vector_manifest_sha256=plan.vector_manifest_sha256,
            metadata_prefix=meta_prefix,
            corpus_mean_key=corpus_mean_key,
            corpus_mean_sha256=contract.corpus_mean_sha256,
            created_at=datetime.now(UTC),
        )
    verify_generation_manifest(
        gen_manifest,
        generation_id=plan.generation_id,
        collection=plan.collection,
        run_config_sha256=state.run_config_sha256,
        artifacts_prefix=artifacts_prefix,
    )
    current = decision.reason == "current"
    if current:
        existing_plan = await shard_reader.read_generation_manifest(
            curated_bucket, artifacts_prefix, plan.generation_id
        )
        if existing_plan.model_copy(update={"created_at": gen_manifest.created_at}) != gen_manifest:
            raise VectorRejected("completed generation manifest differs from planned inputs")
    else:
        await shard_reader.write_generation_manifest(curated_bucket, artifacts_prefix, gen_manifest)

    # GCS checks can span thousands of objects. Keep rollout admission free.
    received = 0
    remaining_list: list[int] = []
    missing_meta: list[int] = []
    expected = 0
    for shard in all_shards:
        existing = await shard_reader.read_shard_receipt(
            curated_bucket, artifacts_prefix, plan.generation_id, shard
        )
        if existing is not None:
            gen_manifest.verify_receipt(shard, existing)
            received += 1
            expected += existing.upserted
            continue
        # Limit the work, never the manifest or receipt checks for the full generation.
        if only_shard is not None and shard != only_shard:
            continue
        remaining_list.append(shard)
        if not current and not await shard_reader.metadata_exists(
            curated_bucket, meta_prefix, shard
        ):
            if export_metadata is None:
                missing_meta.append(shard)
            else:
                await export_metadata(gen_manifest, shard)
    remaining = tuple(remaining_list)

    async with execution("read" if current else "write"):
        if current or received:
            found = await service.inspect(plan.collection)
            if found is None or found.points_count is None or found.points_count < expected:
                raise VectorRejected(
                    "collection missing or incomplete despite receipts, restore before resuming"
                )
            if current:
                if (
                    received != len(all_shards)
                    or expected < 1
                    or found.points_count != expected
                    or found.alias_target != plan.collection
                    or not found.config_matches
                    or not found.payload_indexes_ready
                    or not found.optimizer_ok
                    or found.status != "green"
                ):
                    raise VectorRejected(
                        "completed generation failed verification; reconcile before reuse"
                    )
                return VectorIndexResult(
                    outcome="current",
                    collection=plan.collection,
                    generation_id=plan.generation_id,
                    expected_points=expected,
                )
        if missing_meta:
            sample = ", ".join(str(s) for s in missing_meta[:5])
            raise VectorRejected(
                f"exported metadata Parquet missing in gs://{curated_bucket}/{meta_prefix} "
                f"for {len(missing_meta)} shard(s) ({sample}); export metadata first"
            )
        await _verify_source(progress, plan)
        if await jobs.active_vector_jobs(plan.collection):
            raise VectorRejected(f"Batch workers already active for {plan.collection!r}")
        if remaining:
            await service.prepare(plan.collection)
        if not any(r.plan == plan and r.kind == "started" for r in receipts):
            await progress.record(
                VectorIndexed(
                    plan=plan,
                    kind="started",
                    manifest=state.vector_manifest,
                    recorded_at=datetime.now(UTC),
                )
            )
        if not remaining:
            return VectorIndexResult(
                outcome="shard_complete" if received < len(all_shards) else "ready_to_finalize",
                collection=plan.collection,
                generation_id=plan.generation_id,
            )
        job_name = await jobs.submit_vector_load(
            VectorLoadJob(
                collection=plan.collection,
                generation_id=plan.generation_id,
                embedding_run=contract.embedding_run,
                curated_bucket=curated_bucket,
                artifacts_prefix=artifacts_prefix,
                shards=remaining,
                image_digest=image_digest,
                qdrant_url=qdrant_url,
            )
        )
    return VectorIndexResult(
        outcome="submitted",
        collection=plan.collection,
        generation_id=plan.generation_id,
        batch_job=job_name,
    )


async def reconcile_vector_generation(
    service: VectorIndexService,
    progress: VectorIndexedProgress,
    *,
    execution: Callable[[Literal["read", "write"]], AbstractAsyncContextManager[None]],
    collection: str,
    jobs: VectorBatchJobs,
    shard_reader: VectorShardReader,
    curated_bucket: BucketName,
    artifacts_prefix: str,
    expected_points: int | None = None,
    min_expected_papers: int = 1,
    probe_vector: Sequence[float] | None = None,
    take_snapshot: bool = False,
    poll_interval_seconds: float = 5.0,
    wait_timeout_seconds: float = 3600.0,
) -> VectorIndexResult:
    """Verify complete shard coverage, finalize & snapshot outside admission, then publish."""
    contract = service.contract

    # 1. Refuse publication while any Batch worker targeting this collection is still active.
    if active := await jobs.active_vector_jobs(collection):
        raise VectorRejected(
            f"cannot reconcile {collection!r} while Batch job(s) are active: {', '.join(active)}"
        )

    # 2. Load the started receipt and verify every manifest shard has a durable GCS receipt.
    receipts_before = await progress.receipts()
    started = [
        r for r in receipts_before if r.kind == "started" and r.plan.collection == collection
    ]
    if not started:
        raise VectorRejected(
            f"no started receipt found in vector_indexed for collection {collection!r}"
        )
    start = max(started, key=lambda r: r.recorded_at)
    plan = start.plan

    if (
        semantic_fingerprint(contract) != plan.semantic_fingerprint
        or physical_fingerprint(contract) != plan.physical_fingerprint
    ):
        raise VectorRejected(
            f"active contract fingerprints do not match started plan for {collection!r}"
        )

    gen_manifest = await shard_reader.read_generation_manifest(
        curated_bucket, artifacts_prefix, plan.generation_id
    )
    verified = verify_generation_manifest(
        gen_manifest,
        generation_id=plan.generation_id,
        collection=collection,
        run_config_sha256=plan.run_config_sha256,
        artifacts_prefix=artifacts_prefix,
    )
    pinned_manifest = gen_manifest.vector_manifest
    if (
        verified != contract
        or pinned_manifest != start.manifest
        or gen_manifest.vector_manifest_sha256 != plan.vector_manifest_sha256
        or gen_manifest.papers_uuid != plan.papers_uuid
        or gen_manifest.papers_release != plan.papers_release
        or gen_manifest.papers_block != plan.papers_block
    ):
        raise VectorRejected("GCS manifest differs from started generation")
    derived_expected = 0
    for shard in sorted(pinned_manifest):
        rec = await shard_reader.read_shard_receipt(
            curated_bucket, artifacts_prefix, plan.generation_id, shard
        )
        if rec is None:
            raise VectorRejected(
                f"cannot reconcile {collection!r}: shard {shard} has no durable receipt"
            )
        gen_manifest.verify_receipt(shard, rec)
        derived_expected += rec.upserted

    if derived_expected < min_expected_papers or (
        expected_points is not None and expected_points != derived_expected
    ):
        raise VectorRejected(
            f"invalid expected point count, shard receipts total {derived_expected}, "
            f"minimum {min_expected_papers}, expected {expected_points}"
        )
    async with execution("read"):
        await _verify_source(progress, plan)

    # 3. Long HNSW optimization AND optional snapshot run OUTSIDE admission so deploys can drain.
    probe = probe_vector if probe_vector is not None else _default_probe_vector(contract.dim)
    finalized = await service.finalize(
        FinalizeVectorGeneration(
            collection=collection,
            expected_points=derived_expected,
            poll_interval_seconds=poll_interval_seconds,
            wait_timeout_seconds=wait_timeout_seconds,
        ),
        probe_vector=probe,
    )

    snapshot_name: str | None = None
    if take_snapshot:
        snap = await service.snapshot(SnapshotVectorGeneration(collection=collection))
        snapshot_name = snap.snapshot_name

    # 4. Acquire admission briefly only to re-verify source parity, switch alias, and mark complete.
    async with execution("write"):
        await _verify_source(progress, plan)
        if await jobs.active_vector_jobs(collection):
            raise VectorRejected(f"Batch workers still active for {collection!r}")
        await service.publish(contract.alias, collection, expected_points=derived_expected)
        await progress.record(
            VectorIndexed(
                plan=plan,
                kind="complete",
                manifest=pinned_manifest,
                recorded_at=datetime.now(UTC),
            )
        )
    return VectorIndexResult(
        outcome="published",
        collection=finalized.collection,
        generation_id=plan.generation_id,
        snapshot_name=snapshot_name,
        expected_points=derived_expected,
    )


async def _verify_source(progress: VectorIndexedProgress, plan: VectorGenerationPass) -> None:
    state = await progress.state(plan.embedding_run)
    if state.papers_uuid != plan.papers_uuid or state.run_config_sha256 != plan.run_config_sha256:
        raise VectorRejected("papers table UUID or embedding configuration changed during indexing")
    if state.papers_release != plan.papers_release or state.papers_block != plan.papers_block:
        raise VectorRejected("papers release or block changed during indexing")
    if manifest_digest(state.vector_manifest) != plan.vector_manifest_sha256:
        raise VectorRejected("paper_vectors manifest drifted during vector indexing")
