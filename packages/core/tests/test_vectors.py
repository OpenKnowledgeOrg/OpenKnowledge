"""Core tests for vector transforms, generation planning, and pinned lossless fp16 shard loads."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from datetime import UTC, datetime
from io import BytesIO
from pathlib import Path
from unittest.mock import AsyncMock
from uuid import UUID

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from openknowledge_contracts.vectors import (
    PAPERS_VECTORS,
    PayloadField,
    VectorContract,
    collection_name,
)
from openknowledge_core.embedding_runs.models import (
    GRANITE_R2_V1,
    PaperMetadataPayload,
    RunConfig,
    ValidationCheck,
    ValidationReport,
    VectorFilter,
)
from openknowledge_core.vectors import (
    FinalizeVectorGeneration,
    GenerationInspection,
    IndexVectors,
    LoadVectorShard,
    SnapshotDescription,
    SnapshotVectorGeneration,
    VectorGenerationManifest,
    VectorIndexed,
    VectorIndexService,
    VectorPoint,
    VectorRejected,
    VectorRow,
    VectorShardReceipt,
    VectorState,
    compute_generation_id,
    corpus_mean_digest,
    decode_and_transform_int8,
    load_corpus_mean,
    manifest_digest,
    plan_vector_generation,
    row_to_point,
    transform_vector,
)


class FakeVectorSink:
    def __init__(self) -> None:
        self.prepared: list[tuple[str, VectorContract]] = []
        self.batches: list[tuple[str, list[VectorPoint]]] = []
        self.finalized: list[str] = []
        self.published: list[tuple[str, str]] = []
        self.snapshots: list[str] = []
        self.status_by_collection: dict[str, GenerationInspection] = {}

    async def prepare_generation(self, collection: str, contract: VectorContract) -> bool:
        created = collection not in self.status_by_collection
        self.prepared.append((collection, contract))
        self.status_by_collection.setdefault(
            collection,
            GenerationInspection(
                collection=collection,
                status="green",
                optimizer_ok=True,
                points_count=0,
                indexed_vectors_count=0,
            ),
        )
        return created

    async def write_batch(self, collection: str, points: Sequence[VectorPoint]) -> None:
        pts = list(points)
        self.batches.append((collection, pts))
        prev = self.status_by_collection[collection]
        self.status_by_collection[collection] = prev.model_copy(
            update={"points_count": (prev.points_count or 0) + len(pts)}
        )

    async def finalize(
        self,
        collection: str,
        contract: VectorContract,
        *,
        expected_points: int | None = None,
        probe_vector: Sequence[float] | None = None,
        poll_interval_seconds: float = 5.0,
        wait_timeout_seconds: float = 3600.0,
    ) -> GenerationInspection:
        assert (collection, contract) in self.prepared
        self.finalized.append(collection)
        found = self.status_by_collection[collection]
        if expected_points is not None and found.points_count != expected_points:
            raise VectorRejected(f"expected {expected_points}, got {found.points_count}")
        updated = found.model_copy(
            update={"indexed_vectors_count": found.points_count, "smoke_query_ok": True}
        )
        self.status_by_collection[collection] = updated
        return updated

    async def inspect(
        self, collection: str, contract: VectorContract
    ) -> GenerationInspection | None:
        if collection in self.status_by_collection:
            assert (collection, contract) in self.prepared
        return self.status_by_collection.get(collection)

    async def publish(self, alias: str, collection: str) -> None:
        self.published.append((alias, collection))

    async def create_snapshot(self, collection: str) -> SnapshotDescription:
        self.snapshots.append(collection)
        return SnapshotDescription(name=f"{collection}-snap.snapshot", size_bytes=1234)


class FakeShardReader:
    def __init__(
        self,
        config: RunConfig,
        shards: dict[int, tuple[bytes, int]],
        metadata: dict[int, bytes],
        *,
        blobs: dict[str, bytes] | None = None,
    ) -> None:
        self._config = config
        self._shards = shards
        self.metadata = metadata
        self._blobs = dict(blobs or {})
        self.manifests: dict[str, VectorGenerationManifest] = {}
        self.receipts: dict[tuple[str, int], VectorShardReceipt] = {}
        self.requested_generations: list[tuple[int, int | None]] = []

    async def read_shard_bytes(
        self,
        bucket: str,
        run: str,
        shard: int,
        *,
        expected_generation: int | None = None,
    ) -> tuple[bytes, int]:
        self.requested_generations.append((shard, expected_generation))
        data, gen = self._shards[shard]
        if expected_generation is not None and gen != expected_generation:
            raise VectorRejected(f"shard {shard} generation {gen} != {expected_generation}")
        return data, gen

    async def read_metadata_parquet(self, bucket: str, prefix: str, shard: int) -> bytes:
        return self.metadata[shard]

    async def metadata_exists(self, bucket: str, prefix: str, shard: int) -> bool:
        return shard in self.metadata

    async def read_bytes(self, bucket: str, name: str) -> bytes:
        return self._blobs[name]

    async def write_generation_manifest(
        self, bucket: str, artifacts_prefix: str, manifest: VectorGenerationManifest
    ) -> None:
        self.manifests[manifest.generation_id] = manifest

    async def read_generation_manifest(
        self, bucket: str, artifacts_prefix: str, generation_id: str
    ) -> VectorGenerationManifest:
        return self.manifests[generation_id]

    async def write_shard_receipt(
        self, bucket: str, artifacts_prefix: str, receipt: VectorShardReceipt
    ) -> None:
        self.receipts[(receipt.generation_id, receipt.shard)] = receipt

    async def read_shard_receipt(
        self, bucket: str, artifacts_prefix: str, generation_id: str, shard: int
    ) -> VectorShardReceipt | None:
        return self.receipts.get((generation_id, shard))

    async def run_config(self, run: str) -> RunConfig:
        return self._config


def _make_fp16_shard_bytes(
    config: RunConfig,
    rows: list[tuple[int, str, np.ndarray]],
) -> bytes:
    schema = pa.schema(
        [
            pa.field("corpusid", pa.uint64(), nullable=False),
            pa.field("text_source", pa.string(), nullable=False),
            pa.field("vector_fp16", pa.list_(pa.float16(), config.dim), nullable=False),
        ],
        metadata={"run": config.run, "config_sha256": config.sha256},
    )
    table = pa.table(  # pyright: ignore[reportUnknownMemberType]
        {
            "corpusid": pa.array([r[0] for r in rows], type=pa.uint64()),
            "text_source": pa.array([r[1] for r in rows], type=pa.string()),
            "vector_fp16": pa.array(
                [r[2].astype(np.float16).tolist() for r in rows],
                type=pa.list_(pa.float16(), config.dim),
            ),
        },
        schema=schema,
    )
    buf = BytesIO()
    pq.write_table(table, buf)  # pyright: ignore[reportUnknownMemberType]
    return buf.getvalue()


def _make_metadata_parquet_bytes(rows: list[dict[str, object]], *, papers_uuid: UUID) -> bytes:
    table = pa.Table.from_pylist(rows)  # pyright: ignore[reportUnknownMemberType]
    table = table.replace_schema_metadata(
        {
            "papers_uuid": str(papers_uuid),
            "papers_release": "2026-12-08",
            "papers_block": "1",
            "low": "0",
            "high": "99999",
        }
    )
    buf = BytesIO()
    pq.write_table(table, buf)  # pyright: ignore[reportUnknownMemberType]
    return buf.getvalue()


def test_transform_vector_matches_evaluation_centering_order(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    dim = 16
    raw = (rng.standard_normal(dim).astype(np.float32)) * 10.0
    mean = rng.standard_normal(dim).astype(np.float32)
    mean = mean / np.linalg.norm(mean) * 0.8

    mean_path = tmp_path / "mean.npy"
    np.save(mean_path, mean)
    sha = corpus_mean_digest(mean)
    loaded = load_corpus_mean(mean_path, dim=dim, expected_sha256=sha)
    assert np.array_equal(loaded, mean)

    core_centered = transform_vector(
        raw, dim=dim, transform_mode="corpus_centered", corpus_mean=loaded
    )
    eval_centered = raw / np.linalg.norm(raw) - loaded
    eval_centered /= np.linalg.norm(eval_centered)
    assert core_centered is not None
    assert np.allclose(core_centered, eval_centered, atol=1e-6)
    assert np.isclose(np.linalg.norm(core_centered), 1.0, atol=1e-6)

    assert transform_vector(np.zeros(dim, dtype=np.float32), dim=dim) is None
    bad = raw.copy()
    bad[0] = np.nan
    with pytest.raises(VectorRejected, match="NaN"):
        transform_vector(bad, dim=dim)

    for invalid in (np.nan, np.inf):
        bad_mean = mean.copy()
        bad_mean[0] = invalid
        with pytest.raises(VectorRejected, match="corpus mean contains"):
            transform_vector(raw, dim=dim, transform_mode="corpus_centered", corpus_mean=bad_mean)

    with pytest.raises(VectorRejected, match="digest"):
        load_corpus_mean(mean_path, dim=dim, expected_sha256="0" * 64)


def test_decode_int8_and_row_to_point_handles_missing_and_has_abstract_provenance() -> None:
    dim = 4
    contract = replace(PAPERS_VECTORS, dim=dim)
    vec = np.array([100, 0, 0, 0], dtype=np.int8).tobytes()
    decoded = decode_and_transform_int8(vec, 0.25, dim=dim)
    assert decoded is not None and np.isclose(decoded[0], 1.0)

    row_emb = VectorRow(
        corpusid=10,
        year=2024,
        citation_count=42,
        is_open_access=True,
        text_source="s2_abstract",
        live_has_abstract=False,
        vector_int8=vec,
        scale=0.25,
    )
    kind, point = row_to_point(row_emb, contract=contract)
    assert kind == "upsert" and point is not None
    assert point.payload == {
        "year": 2024,
        "citation_count": 42,
        "is_open_access": True,
        "has_abstract": True,
    }

    live_contract = replace(contract, has_abstract_source="live_paper_abstract_best")
    _, live_point = row_to_point(row_emb, contract=live_contract)
    assert live_point is not None and live_point.payload["has_abstract"] is False
    with pytest.raises(VectorRejected, match="live_has_abstract"):
        row_to_point(row_emb.model_copy(update={"live_has_abstract": None}), contract=live_contract)

    zero_row = VectorRow(corpusid=11, text_source="title_only", vector_int8=bytes(dim), scale=1.0)
    assert row_to_point(zero_row, contract=contract) == ("missing_vector", None)

    deleted_row = VectorRow(corpusid=12, is_deleted=True, vector_int8=vec, scale=0.25)
    assert row_to_point(deleted_row, contract=contract) == ("deleted_paper", None)


def test_paper_metadata_payload_and_vector_filter_citation_count() -> None:
    paper = PaperMetadataPayload(
        year=2024, citation_count=150, is_open_access=True, has_abstract=True
    )
    assert VectorFilter(citation_count_min=100).matches(paper)
    assert not VectorFilter(citation_count_min=200).matches(paper)
    assert not VectorFilter(citation_count_min=1).matches(PaperMetadataPayload(year=2024))


def test_plan_vector_generation_watermarks_on_shard_generations_and_preflight_fails_closed() -> (
    None
):
    papers_uuid = UUID(int=1)
    manifest = {0: {101: 500}, 1: {202: 400}}
    state = VectorState(
        embedding_run=PAPERS_VECTORS.embedding_run,
        run_config_sha256=GRANITE_R2_V1.sha256,
        vector_manifest=manifest,
        papers_uuid=papers_uuid,
        papers_release="2026-12-08",
        papers_block=1,
        target_free_bytes=400 * 10**9,
    )

    mixed = state.model_copy(update={"vector_manifest": {0: {101: 500, 102: 500}}})
    assert "multiple generations" in plan_vector_generation(mixed, [], parts=2).reason

    # Disk capacity preflight fails closed when disk is unknown OR too small.
    unknown_disk = state.model_copy(update={"target_free_bytes": None})
    no_disk_plan = plan_vector_generation(unknown_disk, [], parts=2, required_free_bytes=100)
    assert no_disk_plan.plan is None and "disk space is unknown" in no_disk_plan.reason

    tight = plan_vector_generation(state, [], parts=2, required_free_bytes=450 * 10**9)
    assert tight.plan is None and "insufficient disk space" in tight.reason

    now = datetime.now(UTC)
    report = ValidationReport(
        run=GRANITE_R2_V1.run,
        config_sha256=GRANITE_R2_V1.sha256,
        shards=(0, 1),
        passed=True,
        failures=(),
        checks=(
            ValidationCheck(shard=0, status="done", vectors_generation=101, rows=500),
            ValidationCheck(shard=1, status="done", vectors_generation=202, rows=400),
        ),
        written_at=now,
    )
    wrong = report.model_copy(update={"config_sha256": "0" * 64})
    assert plan_vector_generation(state, [], parts=2, validation_report=wrong).plan is None
    planned = plan_vector_generation(state, [], parts=2, validation_report=report)
    assert planned.reason == "base" and planned.plan is not None
    assert planned.plan.expected_vectors == 900

    receipts = [
        VectorIndexed(plan=planned.plan, kind="started", manifest=manifest, recorded_at=now),
        VectorIndexed(plan=planned.plan, kind="part", part=1, recorded_at=now),
    ]
    assert (
        plan_vector_generation(unknown_disk, receipts, parts=2, required_free_bytes=100).plan
        is None
    )
    resumed = plan_vector_generation(state, receipts, parts=2, validation_report=report)
    assert resumed.reason == "base" and resumed.plan == planned.plan and resumed.finished == {1}

    receipts.append(
        VectorIndexed(plan=planned.plan, kind="complete", manifest=manifest, recorded_at=now)
    )
    assert plan_vector_generation(state, receipts, parts=2).reason == "current"
    for change in ({"papers_release": "2026-12-15"}, {"papers_block": 2}):
        updated = plan_vector_generation(state.model_copy(update=change), receipts, parts=2)
        assert updated.plan and updated.plan.generation_id != planned.plan.generation_id

    reloaded = state.model_copy(update={"vector_manifest": {0: {101: 500}, 1: {203: 400}}})
    rebuilt = plan_vector_generation(reloaded, receipts, parts=2)
    assert rebuilt.reason == "base" and rebuilt.plan is not None
    assert rebuilt.plan.generation_id != planned.plan.generation_id

    phase2 = replace(
        PAPERS_VECTORS,
        payload_schema_version=2,
        payload_fields=(*PAPERS_VECTORS.payload_fields, PayloadField("fields", "keyword")),
    )
    p2_plan = plan_vector_generation(state, receipts, contract=phase2, parts=2)
    assert p2_plan.reason == "base" and p2_plan.plan is not None
    assert p2_plan.plan.collection != planned.plan.collection


async def test_streaming_refuses_live_abstracts_before_preparing_collection() -> None:
    sink = FakeVectorSink()
    contract = replace(PAPERS_VECTORS, has_abstract_source="live_paper_abstract_best")
    service = VectorIndexService(source=AsyncMock(), sink=sink, contract=contract)
    with pytest.raises(VectorRejected, match="metadata export"):
        await service.index(
            IndexVectors(collection="papers", generation_id="test", part=1, parts=1)
        )
    assert not sink.prepared


async def test_load_shard_recovers_centered_contract_and_corpus_mean_from_manifest() -> None:
    """Batch worker recovers centered contract, GCS mean, and pinned shard gen from plan.json."""
    dim = 4
    papers_uuid = UUID(int=99)
    cfg = GRANITE_R2_V1.model_copy(update={"dim": dim})
    mean = np.array([0.0, 0.5, 0.0, 0.0], dtype=np.float32)
    mean_sha = corpus_mean_digest(mean)
    mean_buf = BytesIO()
    np.save(mean_buf, mean)

    # Submitted contract is corpus_centered with 8 shards, while worker default service has raw/4!
    submitted_contract = replace(
        PAPERS_VECTORS,
        dim=dim,
        has_abstract_source="live_paper_abstract_best",
        transform_mode="corpus_centered",
        corpus_mean_sha256=mean_sha,
        collection_spec=replace(PAPERS_VECTORS.collection_spec, shards=8),
    )
    shard_bytes = _make_fp16_shard_bytes(
        cfg,
        [
            (1, "s2_abstract", np.array([3.0, 4.0, 0.0, 0.0], dtype=np.float32)),
            (2, "title_only", np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float32)),
            (3, "openalex_abstract", np.array([0.0, 5.0, 0.0, 0.0], dtype=np.float32)),
            (4, "title_only", np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)),
        ],
    )
    meta_bytes = _make_metadata_parquet_bytes(
        [
            {
                "corpusid": 1,
                "year": 2023,
                "live_has_abstract": False,
                "citation_count": 10,
                "is_open_access": True,
                "is_deleted": False,
            },
            {
                "corpusid": 2,
                "year": 2021,
                "live_has_abstract": True,
                "citation_count": 0,
                "is_open_access": False,
                "is_deleted": False,
            },
            {
                "corpusid": 3,
                "year": 2022,
                "live_has_abstract": True,
                "citation_count": 5,
                "is_open_access": False,
                "is_deleted": True,
            },
        ],
        papers_uuid=papers_uuid,
    )
    sink = FakeVectorSink()
    reader = FakeShardReader(
        cfg,
        {0: (shard_bytes, 777)},
        {0: meta_bytes},
        blobs={"means/granite.npy": mean_buf.getvalue()},
    )
    generation_id = compute_generation_id(
        submitted_contract,
        vector_manifest_sha256=manifest_digest({0: {777: 4}}),
        papers_uuid=papers_uuid,
        papers_release="2026-12-08",
        papers_block=1,
        run_config_sha256=cfg.sha256,
    )
    gen_manifest = VectorGenerationManifest(
        generation_id=generation_id,
        collection=collection_name(submitted_contract, generation_id=generation_id),
        contract=submitted_contract.to_dict(),
        papers_uuid=papers_uuid,
        papers_release="2026-12-08",
        papers_block=1,
        vector_manifest={0: {777: 4}},
        vector_manifest_sha256=manifest_digest({0: {777: 4}}),
        metadata_prefix=f"vectors/generations/{generation_id}/metadata",
        corpus_mean_key="means/granite.npy",
        corpus_mean_sha256=mean_sha,
        created_at=datetime.now(UTC),
    )
    await reader.write_generation_manifest(
        "example-project-curated", "vectors/generations", gen_manifest
    )

    # Worker starts with default raw/4 contract — MUST use manifest's centered/8 contract!
    service = VectorIndexService(
        sink=sink, shard_reader=reader, contract=PAPERS_VECTORS, snapshots=sink, batch_size=2
    )
    command = LoadVectorShard(
        collection=gen_manifest.collection,
        generation_id=generation_id,
        embedding_run=cfg.run,
        curated_bucket="example-project-curated",
        artifacts_prefix="vectors/generations",
        shard=0,
    )
    result = await service.load_shard(command)
    assert result.upserted == 1
    assert result.skipped_zero_vector == 1
    assert result.skipped_missing_metadata == 2
    assert result.vectors_generation == 777
    assert reader.requested_generations == [(0, 777)]
    assert sink.prepared[0][1] == submitted_contract

    written = sink.batches[0][1][0]
    expected_vec = np.array([0.6, 0.3, 0.0, 0.0], dtype=np.float32)
    expected_vec /= np.linalg.norm(expected_vec)
    assert np.allclose(written.vector, expected_vec, atol=1e-3)
    assert written.payload["has_abstract"] is False

    # Durable per-shard receipt was written to GCS!
    receipt = await reader.read_shard_receipt(
        "example-project-curated", "vectors/generations", generation_id, 0
    )
    assert receipt is not None and receipt.upserted == 1 and receipt.vectors_generation == 777

    retry = await service.load_shard(command)
    assert retry == result.model_copy(update={"requests": 0})
    assert reader.requested_generations == [(0, 777)] and len(sink.batches) == 1
    reader.receipts[generation_id, 0] = receipt.model_copy(update={"vectors_generation": 778})
    with pytest.raises(VectorRejected, match="receipt identity"):
        await service.load_shard(command)
    del reader.receipts[generation_id, 0]

    table = pq.ParquetFile(BytesIO(meta_bytes)).read().drop(["live_has_abstract"])
    for extra in ({}, {"live_has_abstract": None}):
        rows = [dict(row, **extra) for row in table.to_pylist()]
        reader.metadata[0] = _make_metadata_parquet_bytes(rows, papers_uuid=papers_uuid)
        with pytest.raises(VectorRejected, match="live_has_abstract"):
            await service.load_shard(command)

    # Metadata Parquet with wrong papers_uuid is refused.
    bad_meta = _make_metadata_parquet_bytes(
        [
            {
                "corpusid": 1,
                "year": 2023,
                "live_has_abstract": False,
                "citation_count": 10,
                "is_open_access": True,
                "is_deleted": False,
            }
        ],
        papers_uuid=UUID(int=999),
    )
    reader.metadata[0] = bad_meta
    with pytest.raises(VectorRejected, match="papers_uuid"):
        await service.load_shard(command)

    control = VectorIndexService(
        sink=sink, contract=submitted_contract, corpus_mean=mean, snapshots=sink
    )
    fin = await control.finalize(
        FinalizeVectorGeneration(collection=gen_manifest.collection, expected_points=1)
    )
    assert fin.points_count == 1
    snap = await control.snapshot(SnapshotVectorGeneration(collection=gen_manifest.collection))
    assert snap.snapshot_name.endswith(".snapshot")
    await control.publish("papers_vectors", gen_manifest.collection, expected_points=1)
    assert sink.published == [("papers_vectors", gen_manifest.collection)]
