"""Plan immutable vector generation builds bound to embedding_runs shard generations.

Builds are watermarked by the validated embedding run's exact ``{shard: {source_generation: rows}}``
manifest, the papers metadata snapshot and semantic and physical contract fingerprints. On the
frozen corpus, every build is an immutable, resumable base generation with explicit disk
preflight and verification before alias publication.
"""

from __future__ import annotations

import json
from datetime import datetime
from hashlib import sha256
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, NonNegativeInt, PositiveInt

from openknowledge_contracts.datasets import ReleaseId
from openknowledge_contracts.vectors import (
    PAPERS_VECTORS,
    VectorContract,
    collection_name,
    contract_fingerprint,
    physical_fingerprint,
    semantic_fingerprint,
)
from openknowledge_core.embedding_runs.models import ValidationReport
from openknowledge_core.vectors.errors import VectorRejected
from openknowledge_core.vectors.models import CollectionName, VectorGenerationManifest

type VectorManifest = dict[int, dict[int, int]]
"""``{shard: {source_generation: paper_count}}`` as reported by ``paper_vectors``."""


def manifest_digest(manifest: VectorManifest) -> str:
    """Canonical SHA-256 over a sorted ``{shard: {generation: count}}`` manifest."""
    normalized = [
        [int(shard), [[int(gen), int(count)] for gen, count in sorted(gens.items())]]
        for shard, gens in sorted(manifest.items())
    ]
    raw = json.dumps(normalized, separators=(",", ":")).encode("utf-8")
    return sha256(raw).hexdigest()


def manifest_total_rows(manifest: VectorManifest) -> int:
    return sum(count for gens in manifest.values() for count in gens.values())


def multi_generation_shards(manifest: VectorManifest) -> tuple[int, ...]:
    """Shards holding more than one source generation are mid-reload and not ready."""
    return tuple(sorted(shard for shard, gens in manifest.items() if len(gens) > 1))


def expected_manifest_from_validation(report: ValidationReport) -> VectorManifest:
    """Extract the expected ``{shard: {vectors_generation: rows}}`` map from a passed report."""
    expected: VectorManifest = {}
    for check in report.checks:
        if check.status == "done":
            assert check.vectors_generation is not None and check.rows is not None
            expected[check.shard] = {check.vectors_generation: check.rows}
    return expected


def compute_generation_id(
    contract: VectorContract,
    *,
    vector_manifest_sha256: str,
    papers_uuid: UUID,
    papers_release: ReleaseId,
    papers_block: int,
    run_config_sha256: str | None = None,
) -> str:
    """Unique deterministic generation ID binding semantic + physical + source identities."""
    return contract_fingerprint(
        contract,
        extra={
            "vector_manifest_sha256": vector_manifest_sha256,
            "papers_uuid": str(papers_uuid),
            "papers_release": papers_release,
            "papers_block": papers_block,
            "run_config_sha256": run_config_sha256,
        },
    )


def verify_generation_manifest(
    manifest: VectorGenerationManifest,
    *,
    generation_id: str,
    collection: str,
    run_config_sha256: str | None,
    artifacts_prefix: str,
) -> VectorContract:
    """Check the actual contents against the externally pinned generation before use."""
    contract = VectorContract.from_dict(manifest.contract)
    digest = manifest_digest(manifest.vector_manifest)
    prefix = artifacts_prefix.strip("/")
    metadata_prefix = f"{prefix}/{generation_id}/metadata".lstrip("/")
    if (
        digest != manifest.vector_manifest_sha256
        or manifest.generation_id != generation_id
        or compute_generation_id(
            contract,
            vector_manifest_sha256=digest,
            papers_uuid=manifest.papers_uuid,
            papers_release=manifest.papers_release,
            papers_block=manifest.papers_block,
            run_config_sha256=run_config_sha256,
        )
        != generation_id
        or manifest.collection != collection
        or collection_name(contract, generation_id=generation_id) != collection
        or manifest.metadata_prefix != metadata_prefix
        or manifest.corpus_mean_sha256 != contract.corpus_mean_sha256
    ):
        raise VectorRejected(f"generation manifest does not match pinned plan for {collection!r}")
    return contract


class VectorState(BaseModel):
    """Live ClickHouse state observed before planning or publishing a vector generation."""

    model_config = ConfigDict(frozen=True)

    embedding_run: str = PAPERS_VECTORS.embedding_run
    run_config_sha256: str | None = None
    vector_manifest: VectorManifest = {}
    shard_width: PositiveInt = 100_000
    papers_uuid: UUID | None = None
    papers_release: ReleaseId | None = None
    papers_block: NonNegativeInt | None = None
    target_free_bytes: NonNegativeInt | None = None
    """Optional target-host free space check for disk capacity preflight."""


class VectorGenerationPass(BaseModel):
    """Immutable execution plan for one generation build, copied onto every part receipt."""

    model_config = ConfigDict(frozen=True)

    generation_id: str
    collection: CollectionName
    alias: CollectionName = PAPERS_VECTORS.alias
    contract_version: PositiveInt = PAPERS_VECTORS.version
    payload_schema_version: PositiveInt = PAPERS_VECTORS.payload_schema_version
    embedding_run: str = PAPERS_VECTORS.embedding_run
    run_config_sha256: str | None = None
    transform_mode: Literal["raw", "corpus_centered"] = PAPERS_VECTORS.transform_mode
    corpus_mean_sha256: str | None = None
    semantic_fingerprint: str
    physical_fingerprint: str
    papers_uuid: UUID
    papers_release: ReleaseId
    papers_block: NonNegativeInt
    vector_manifest_sha256: str
    expected_vectors: PositiveInt
    shard_width: PositiveInt = 100_000
    parts: PositiveInt
    low: NonNegativeInt = 0
    high: NonNegativeInt = 0


class VectorIndexed(BaseModel):
    """One durable receipt in ClickHouse ``vector_indexed``.

    The full ``manifest`` is stored only on ``started`` and ``complete`` receipts so per-part
    receipts remain compact even across thousands of shards.
    """

    model_config = ConfigDict(frozen=True)

    plan: VectorGenerationPass
    kind: Literal["started", "part", "complete"]
    part: NonNegativeInt = 0
    recorded_at: datetime
    manifest: VectorManifest | None = None


class VectorPlan(BaseModel):
    model_config = ConfigDict(frozen=True)

    plan: VectorGenerationPass | None = None
    reason: str
    finished: frozenset[int] = frozenset()


def plan_vector_generation(
    state: VectorState,
    receipts: list[VectorIndexed],
    *,
    contract: VectorContract = PAPERS_VECTORS,
    parts: int,
    validation_report: ValidationReport | None = None,
    min_expected_vectors: int | None = None,
    required_free_bytes: int | None = None,
) -> VectorPlan:
    """Plan or resume an immutable generation base build, or report ``current``."""
    if state.papers_uuid is None:
        return VectorPlan(reason="papers table UUID is missing")
    if state.papers_release is None or state.papers_block is None:
        return VectorPlan(reason="papers release or block is missing")
    if state.embedding_run != contract.embedding_run:
        return VectorPlan(
            reason=f"observed embedding run {state.embedding_run!r} does not match "
            f"{contract.embedding_run!r}"
        )
    if not state.vector_manifest:
        return VectorPlan(reason=f"no paper_vectors rows found for run {contract.embedding_run!r}")
    if any(
        not gens or any(gen <= 0 or count <= 0 for gen, count in gens.items())
        for gens in state.vector_manifest.values()
    ):
        return VectorPlan(reason="invalid paper_vectors generation or row count")
    mixed = multi_generation_shards(state.vector_manifest)
    if mixed:
        sample = ", ".join(str(s) for s in mixed[:5])
        return VectorPlan(
            reason=f"paper_vectors shards have multiple generations ({sample}); not ready"
        )

    run_config_sha = state.run_config_sha256
    if validation_report is not None:
        if not validation_report.passed:
            return VectorPlan(reason="embedding run validation report did not pass")
        if validation_report.run != contract.embedding_run:
            return VectorPlan(
                reason=f"validation report run {validation_report.run!r} does not match "
                f"{contract.embedding_run!r}"
            )
        checks = [check.shard for check in validation_report.checks]
        if len(set(checks)) != len(checks) or sorted(checks) != sorted(validation_report.shards):
            return VectorPlan(reason="validation report has missing or duplicate shard checks")
        expected = expected_manifest_from_validation(validation_report)
        if state.vector_manifest != expected:
            return VectorPlan(
                reason="paper_vectors shard generations or row counts do not match the validated "
                "embedding run report"
            )
        if validation_report.config_sha256 != run_config_sha:
            return VectorPlan(reason="validation report config_sha256 does not match embedding run")

    total_rows = manifest_total_rows(state.vector_manifest)
    if total_rows < 1:
        return VectorPlan(reason=f"paper_vectors holds 0 rows for run {contract.embedding_run!r}")
    if min_expected_vectors is not None and total_rows < min_expected_vectors:
        return VectorPlan(
            reason=f"paper_vectors holds {total_rows} rows for {contract.embedding_run!r}, "
            f"below required minimum {min_expected_vectors}"
        )

    digest = manifest_digest(state.vector_manifest)
    gen_id = compute_generation_id(
        contract,
        vector_manifest_sha256=digest,
        papers_uuid=state.papers_uuid,
        papers_release=state.papers_release,
        papers_block=state.papers_block,
        run_config_sha256=run_config_sha,
    )

    matching = [r for r in receipts if r.plan.generation_id == gen_id]
    completed = [r.plan for r in matching if r.kind == "complete"]
    if completed:
        return VectorPlan(plan=completed[-1], reason="current")

    # Disk capacity preflight fails closed when required_free_bytes is requested.
    if required_free_bytes is not None:
        if state.target_free_bytes is None:
            return VectorPlan(
                reason=f"disk preflight requires at least {required_free_bytes} free bytes "
                "but target host disk space is unknown"
            )
        free = state.target_free_bytes
        if free < required_free_bytes:
            return VectorPlan(
                reason=f"insufficient disk space for a new vector generation: "
                f"{free} bytes free, need at least {required_free_bytes} bytes"
            )

    unfinished = [
        r
        for r in matching
        if r.kind == "started" and r.plan.parts == parts and r.plan not in completed
    ]
    if unfinished:
        plan = max(unfinished, key=lambda r: r.recorded_at).plan
        finished = frozenset(r.part for r in matching if r.kind == "part" and r.plan == plan)
        return VectorPlan(plan=plan, reason="base", finished=finished)

    name = collection_name(contract, generation_id=gen_id)
    return VectorPlan(
        plan=VectorGenerationPass(
            generation_id=gen_id,
            collection=name,
            alias=contract.alias,
            contract_version=contract.version,
            payload_schema_version=contract.payload_schema_version,
            embedding_run=contract.embedding_run,
            run_config_sha256=run_config_sha,
            transform_mode=contract.transform_mode,
            corpus_mean_sha256=contract.corpus_mean_sha256,
            semantic_fingerprint=semantic_fingerprint(contract),
            physical_fingerprint=physical_fingerprint(contract),
            papers_uuid=state.papers_uuid,
            papers_release=state.papers_release,
            papers_block=state.papers_block,
            vector_manifest_sha256=digest,
            expected_vectors=total_rows,
            shard_width=state.shard_width,
            parts=parts,
        ),
        reason="base",
    )
