"""Pipeline tests for pinned Batch vector orchestration, admission safety, and CLI wiring."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from datetime import UTC, datetime
from unittest.mock import Mock
from uuid import UUID

import pytest
from click.testing import CliRunner
from prefect import flow

from openknowledge_contracts.vectors import PAPERS_VECTORS, VectorContract
from openknowledge_core.embedding_runs.models import GRANITE_R2_V1, JobSummary, RunConfig
from openknowledge_core.vectors import (
    GenerationInspection,
    SnapshotDescription,
    VectorGenerationManifest,
    VectorIndexed,
    VectorIndexService,
    VectorLoadJob,
    VectorPoint,
    VectorRejected,
    VectorShardReceipt,
    VectorState,
)
from openknowledge_pipelines import admission, cli, deployments
from openknowledge_pipelines.flows.vector_index import (
    VectorIndexResult,
    reconcile_vector_generation,
    submit_vector_generation,
)

_DEFAULT_PAPERS_UUID = UUID(int=1)


class _FakeSink:
    def __init__(self, *, assert_outside_admission: bool = True) -> None:
        self.prepared: list[str] = []
        self.points: dict[str, dict[int, VectorPoint]] = {}
        self.alias_target: str | None = None
        self.snapshots: list[str] = []
        self.assert_outside_admission = assert_outside_admission
        self.finalize_slots_observed: list[int] = []
        self.snapshot_slots_observed: list[int] = []
        self.probes_observed: list[Sequence[float] | None] = []

    async def prepare_generation(self, collection: str, contract: VectorContract) -> bool:
        created = collection not in self.points
        self.prepared.append(collection)
        self.points.setdefault(collection, {})
        return created

    async def write_batch(self, collection: str, points: Sequence[VectorPoint]) -> None:
        for p in points:
            self.points[collection][p.corpusid] = p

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
        slots = admission.status().active_slots
        self.finalize_slots_observed.append(slots)
        self.probes_observed.append(probe_vector)
        if self.assert_outside_admission:
            assert slots == 0, "finalize must run OUTSIDE admission so deploys can drain"
        count = len(self.points.get(collection, {}))
        if expected_points is not None and count != expected_points:
            raise VectorRejected(f"expected {expected_points} points, got {count}")
        return GenerationInspection(
            collection=collection,
            status="green",
            optimizer_ok=True,
            points_count=count,
            indexed_vectors_count=count,
            smoke_query_ok=probe_vector is not None,
        )

    async def inspect(
        self, collection: str, contract: VectorContract
    ) -> GenerationInspection | None:
        if collection not in self.points:
            return None
        count = len(self.points[collection])
        return GenerationInspection(
            collection=collection,
            status="green",
            optimizer_ok=True,
            points_count=count,
            indexed_vectors_count=count,
            alias_target=self.alias_target,
        )

    async def publish(self, alias: str, collection: str) -> None:
        assert admission.status().active_slots == 1
        self.alias_target = collection

    async def create_snapshot(self, collection: str) -> SnapshotDescription:
        slots = admission.status().active_slots
        self.snapshot_slots_observed.append(slots)
        if self.assert_outside_admission:
            assert slots == 0, "snapshot must run OUTSIDE admission so deploys can drain"
        self.snapshots.append(collection)
        return SnapshotDescription(name=f"{collection}.snapshot", size_bytes=99)


class _FakeProgress:
    def __init__(self, papers_uuid: UUID = _DEFAULT_PAPERS_UUID) -> None:
        self.papers_uuid = papers_uuid
        self.release = "2026-12-08"
        self.rows: list[VectorIndexed] = []
        self.manifest = {0: {10: 2}, 1: {20: 1}}

    async def state(self, embedding_run: str) -> VectorState:
        return VectorState(
            embedding_run=embedding_run,
            vector_manifest=dict(self.manifest),
            papers_uuid=self.papers_uuid,
            papers_release=self.release,
            papers_block=1,
        )

    async def receipts(self) -> list[VectorIndexed]:
        return list(self.rows)

    async def record(self, receipt: VectorIndexed) -> None:
        self.rows.append(receipt)


class _FakeBatchJobs:
    def __init__(self) -> None:
        self.submitted: list[VectorLoadJob] = []
        self.active: list[str] = []

    async def submit_vector_load(self, job: VectorLoadJob) -> str:
        self.submitted.append(job)
        return f"projects/p/locations/r/jobs/vec-{job.generation_id}"

    async def active_vector_jobs(self, collection: str) -> list[str]:
        return list(self.active)

    async def describe(self, name: str) -> JobSummary:
        return JobSummary(
            name=name,
            state="SUCCEEDED",
            tasks={"SUCCEEDED": 1},
            run_seconds=10.0,
            labels={},
        )


class _FakeShardArtifacts:
    def __init__(self, *, metadata_shards: set[int]) -> None:
        self.metadata_shards = set(metadata_shards)
        self.manifests: dict[str, VectorGenerationManifest] = {}
        self.receipts: dict[tuple[str, int], VectorShardReceipt] = {}

    async def read_shard_bytes(
        self, bucket: str, run: str, shard: int, *, expected_generation: int | None = None
    ) -> tuple[bytes, int]:
        return b"", expected_generation or 1

    async def read_metadata_parquet(self, bucket: str, prefix: str, shard: int) -> bytes:
        return b""

    async def metadata_exists(self, bucket: str, prefix: str, shard: int) -> bool:
        return shard in self.metadata_shards

    async def read_bytes(self, bucket: str, name: str) -> bytes:
        return b""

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
        return GRANITE_R2_V1


@pytest.mark.usefixtures("prefect_server")
async def test_submit_and_reconcile_enforces_complete_shards_and_releases_admission() -> None:
    contract = replace(PAPERS_VECTORS, dim=4)
    sink = _FakeSink(assert_outside_admission=True)
    progress = _FakeProgress()
    jobs = _FakeBatchJobs()
    artifacts = _FakeShardArtifacts(metadata_shards={0})
    service = VectorIndexService(sink=sink, contract=contract, snapshots=sink)

    @flow(persist_result=False)
    async def submit_flow(only_shard: int | None = None) -> VectorIndexResult:
        return await submit_vector_generation(
            service,
            progress,
            jobs,
            artifacts,
            execution=lambda mode: admission.execution(
                release_on_exception=True, release_on_cancel=mode == "read"
            ),
            curated_bucket="example-project-curated",
            artifacts_prefix="vectors/generations",
            image_digest="sha256:" + "a" * 64,
            qdrant_url="https://qdrant.example:8443",
            only_shard=only_shard,
        )

    # Missing exported metadata for shard 1 blocks a full submission.
    with pytest.raises(VectorRejected, match="exported metadata Parquet missing"):
        await submit_flow()
    assert not jobs.submitted

    # The preflight needs only shard 0's metadata but pins both source shards.
    submitted = await submit_flow(only_shard=0)
    assert submitted.outcome == "submitted" and submitted.collection is not None
    assert submitted.generation_id is not None
    assert artifacts.manifests[submitted.generation_id].vector_manifest == progress.manifest
    assert [job.shards for job in jobs.submitted] == [(0,)]
    assert admission.status().active_slots == 0

    @flow(persist_result=False)
    async def reconcile_flow(minimum: int = 1) -> VectorIndexResult:
        assert submitted.collection is not None
        return await reconcile_vector_generation(
            service,
            progress,
            execution=lambda mode: admission.execution(
                release_on_exception=True, release_on_cancel=mode == "read"
            ),
            collection=submitted.collection,
            jobs=jobs,
            shard_reader=artifacts,
            min_expected_papers=minimum,
            curated_bucket="example-project-curated",
            artifacts_prefix="vectors/generations",
            take_snapshot=True,
        )

    # 1) Refuses reconcile while Batch job is still active!
    jobs.active = ["projects/p/locations/r/jobs/running"]
    with pytest.raises(VectorRejected, match="while Batch job"):
        await reconcile_flow()
    jobs.active = []

    # 2) Refuses partial load when shard 1 has no durable GCS receipt!
    now = datetime.now(UTC)
    sink.points[submitted.collection][1] = VectorPoint(corpusid=1, vector=(1.0, 0.0, 0.0, 0.0))
    sink.points[submitted.collection][2] = VectorPoint(corpusid=2, vector=(0.0, 1.0, 0.0, 0.0))
    await artifacts.write_shard_receipt(
        "example-project-curated",
        "vectors/generations",
        VectorShardReceipt(
            generation_id=submitted.generation_id,
            collection=submitted.collection,
            shard=0,
            vectors_generation=10,
            upserted=2,
            completed_at=now,
        ),
    )
    with pytest.raises(VectorRejected, match="no durable receipt"):
        await reconcile_flow()
    assert sink.alias_target is None

    assert (await submit_flow(only_shard=0)).outcome == "shard_complete"
    assert len(jobs.submitted) == 1
    artifacts.metadata_shards.add(1)
    resubmitted = await submit_flow()
    assert resubmitted.outcome == "submitted"
    assert jobs.submitted[-1].shards == (1,)
    assert resubmitted.generation_id == submitted.generation_id

    # 3) Write shard 1 with matching generation, then test manifest drift refusal!
    sink.points[submitted.collection][3] = VectorPoint(corpusid=3, vector=(0.0, 0.0, 1.0, 0.0))
    await artifacts.write_shard_receipt(
        "example-project-curated",
        "vectors/generations",
        VectorShardReceipt(
            generation_id=submitted.generation_id,
            collection=submitted.collection,
            shard=1,
            vectors_generation=20,
            upserted=1,
            completed_at=now,
        ),
    )
    gen = submitted.generation_id
    original = artifacts.manifests[gen]
    artifacts.manifests[gen] = original.model_copy(update={"vector_manifest": {0: {10: 2}}})
    with pytest.raises(VectorRejected, match="generation manifest"):
        await reconcile_flow()
    artifacts.manifests[gen] = original
    receipt = artifacts.receipts[gen, 0]
    for change in ({"collection": "other"}, {"upserted": 1}):
        artifacts.receipts[gen, 0] = receipt.model_copy(update=change)
        with pytest.raises(VectorRejected, match="receipt identity or row count"):
            await reconcile_flow()
    artifacts.receipts[gen, 0] = receipt
    with pytest.raises(VectorRejected, match="expected point count"):
        await reconcile_flow(minimum=4)
    progress.release = "2026-12-15"
    with pytest.raises(VectorRejected, match="papers release"):
        await reconcile_flow()
    progress.release = "2026-12-08"
    progress.manifest = {0: {10: 2}, 1: {21: 1}}
    with pytest.raises(VectorRejected, match="manifest drifted"):
        await reconcile_flow()
    assert sink.alias_target is None

    # 4) With matching manifest & all 3 points accounted for, finalize & snapshot run outside
    #    admission with a unit smoke probe, then alias publishes atomically!
    progress.manifest = {0: {10: 2}, 1: {20: 1}}
    published = await reconcile_flow()
    assert published.outcome == "published"
    assert published.expected_points == 3
    assert published.snapshot_name == f"{submitted.collection}.snapshot"
    assert sink.finalize_slots_observed[-1] == 0
    assert sink.snapshot_slots_observed[-1] == 0
    assert sink.probes_observed[-1] == (1.0, 0.0, 0.0, 0.0)
    assert sink.alias_target == submitted.collection
    assert admission.status().active_slots == 0
    assert [r.kind for r in progress.rows] == ["started", "complete"]
    assert (await submit_flow()).outcome == "current"
    sink.alias_target = "other"
    jobs.active = ["running"]
    with pytest.raises(VectorRejected, match="active Batch"):
        await submit_flow()
    jobs.active = []
    del sink.points[submitted.collection][3]
    with pytest.raises(VectorRejected, match="incomplete"):
        await submit_flow()
    assert sink.alias_target == "other"


def test_vector_cli_group_and_deployments_registered() -> None:
    assert deployments.QDRANT_LIMIT == "qdrant"
    assert callable(deployments.vector_index_submit)
    assert callable(deployments.vector_index_reconcile)

    runner = CliRunner()
    help_res = runner.invoke(cli.main, ["vector", "--help"])
    assert help_res.exit_code == 0
    for cmd in ("export-metadata", "load-shard", "submit", "finalize", "inspect", "snapshot"):
        assert cmd in help_res.output

    # load-shard rejects missing --shard / OKP_SHARDS cleanly.
    bad = runner.invoke(
        cli.main,
        [
            "vector",
            "load-shard",
            "--collection",
            "c",
            "--generation-id",
            "g",
            "--run",
            "granite-r2-v1",
            "--bucket",
            "example-project-curated",
        ],
    )
    assert bad.exit_code != 0 and "OKP_SHARDS" in bad.output


def test_vector_submit_requires_explicit_storage(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cli, "_require_managed_server", Mock())
    names = (
        "OKP_VECTOR_BATCH_ZONE",
        "OKP_VECTOR_DATATYPE",
        "OKP_VECTOR_QUANTIZATION_MODE",
        "OKP_VECTOR_QUANTIZATION_BITS",
        "OKP_VECTOR_QUANTIZATION_ALWAYS_RAM",
        "OKP_VECTOR_USE_MEMORY_TIERS",
    )
    for name in names:
        monkeypatch.delenv(name, raising=False)
    result = CliRunner().invoke(cli.main, ["vector", "submit"])
    assert result.exit_code != 0
    for name in names:
        assert f"{name} is not set" in result.output
    mismatch = CliRunner().invoke(
        cli.main,
        ["vector", "submit", "--only-shard", "0"],
        env={"OKP_VECTOR_BATCH_ZONE": "europe-west1-a", "OKP_BATCH_REGION": "europe-west4"},
    )
    assert mismatch.exit_code == 1
    assert "OKP_VECTOR_BATCH_ZONE: use the builder zone in OKP_BATCH_REGION" in mismatch.output


def test_vector_inspect_rejects_incompatible_storage() -> None:
    result = CliRunner().invoke(
        cli.main,
        ["vector", "inspect", "--collection", "papers"],
        env={
            "OKP_CLICKHOUSE_URL": "http://localhost:8123",
            "CLICKHOUSE_PASSWORD": "test",
            "OKP_QDRANT_URL": "http://localhost:6333",
            "OKP_VECTOR_DATATYPE": "turbo8",
            "OKP_VECTOR_QUANTIZATION_MODE": "binary",
            "OKP_VECTOR_QUANTIZATION_BITS": "1.5bit",
            "OKP_VECTOR_QUANTIZATION_ALWAYS_RAM": "true",
            "OKP_VECTOR_USE_MEMORY_TIERS": "false",
        },
    )
    assert result.exit_code == 1
    assert "Error: turbo8/turbo4 vector_datatype requires" in result.output


def test_export_to_batch_worker_round_trip(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pass actual exported Parquet and Batch commands through the worker CLI and GCS reader."""
    import asyncio
    import json
    from contextlib import nullcontext
    from functools import partial
    from io import BytesIO
    from types import SimpleNamespace

    import httpx
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq

    from openknowledge_adapters import batch, clickhouse, gcs, qdrant
    from openknowledge_contracts.manifests import ObjectPath
    from openknowledge_core.embedding_runs.shards import ShardText, vector_table
    from openknowledge_pipelines.settings import VectorBatchSettings
    from tests.fakes.ports import FakeStore

    bucket = "test-curated"
    store = FakeStore()
    jobs = _FakeBatchJobs()
    sink = _FakeSink()
    cfg = GRANITE_R2_V1
    vectors = vector_table(
        cfg,
        ShardText((42,), ("s2_abstract",), ("sample",), 0),
        [1],
        np.ones((1, cfg.dim), dtype=np.float32),
        input_sha="0" * 64,
    )
    buf = BytesIO()
    pq.write_table(vectors, buf)  # pyright: ignore[reportUnknownMemberType]
    generation = store.put(
        ObjectPath(bucket=bucket, name=f"embeddings/{cfg.run}/vectors/shard-000000.parquet"),
        buf.getvalue(),
    )
    report = {
        "run": cfg.run,
        "config_sha256": cfg.sha256,
        "shards": [0],
        "passed": True,
        "failures": [],
        "checks": [{"shard": 0, "status": "done", "vectors_generation": generation, "rows": 1}],
        "written_at": datetime.now(UTC).isoformat(),
    }
    store.put(ObjectPath(bucket=bucket, name="report.json"), json.dumps(report).encode())

    def respond(request: httpx.Request) -> httpx.Response:
        sql = request.url.params.get("query") or request.content.decode()
        if "FROM applied" in sql:
            return httpx.Response(
                200, json={"target_uuid": str(_DEFAULT_PAPERS_UUID), "release": "2026-12-08"}
            )
        if "system.tables" in sql:
            return httpx.Response(
                200, json={"name": "papers", "uuid": str(_DEFAULT_PAPERS_UUID), "block": 1}
            )
        if "max(source_release)" in sql:
            return httpx.Response(200, json={"release": "2026-12-08"})
        if "paper_vectors FINAL" in sql:
            return httpx.Response(200, json={"shard": 0, "generation": generation, "papers": 1})
        if "vector_indexed" in sql:
            return httpx.Response(200, text="")
        assert "FORMAT Parquet" in sql
        metadata = BytesIO()
        pq.write_table(  # pyright: ignore[reportUnknownMemberType]
            pa.table(  # pyright: ignore[reportUnknownMemberType]
                {"corpusid": [42], "year": [2025], "citation_count": [7], "is_open_access": [True]}
            ),
            metadata,
        )
        return httpx.Response(200, content=metadata.getvalue())

    monkeypatch.setattr(
        clickhouse, "connect", partial(clickhouse.connect, transport=httpx.MockTransport(respond))
    )
    monkeypatch.setattr(gcs, "connect", Mock(return_value=nullcontext(store)))
    monkeypatch.setattr(
        qdrant, "connect", Mock(return_value=nullcontext(SimpleNamespace(sink=sink)))
    )
    connect_batch = Mock(return_value=nullcontext(jobs))
    monkeypatch.setattr(batch, "connect_vectors", connect_batch)
    monkeypatch.setenv("OKP_VECTOR_ID_TRACKER_MEMORY", "cached")
    monkeypatch.setenv("OKP_VECTOR_BATCH_ZONE", "europe-west4-b")
    monkeypatch.setattr(admission, "execution", Mock(return_value=nullcontext()))
    monkeypatch.setattr("openknowledge_pipelines.flows.vector_index.get_run_logger", Mock())
    settings = VectorBatchSettings.model_validate(
        dict(
            clickhouse_url="http://localhost:8123",
            CLICKHOUSE_PASSWORD="test",
            qdrant_url="http://localhost:6333",
            vector_datatype="turbo8",
            vector_quantization_mode="turbo",
            vector_quantization_bits="2bit",
            vector_quantization_always_ram=False,
            vector_use_memory_tiers=True,
            vector_curated_bucket=bucket,
            vector_validation_report_key="report.json",
            vector_required_free_bytes=10,
            vector_target_free_bytes=20,
            vector_min_expected_papers=1,
            image_digest="sha256:" + "a" * 64,
            batch_project="project",
            batch_region="europe-west4",
            batch_network="network",
            vector_batch_subnetwork="subnet",
            vector_batch_service_account="account",
            vector_batch_image_repository="image",
        )
    )
    with monkeypatch.context() as control:
        control.setattr(cli, "_require_managed_server", Mock())
        control.setattr(cli, "_settings", Mock(return_value=settings))
        control.setattr(deployments, "VectorBatchSettings", Mock(return_value=settings))
        control.setattr(deployments, "one_qdrant_writer", nullcontext)
        control.setattr(deployments, "one_clickhouse_reader", nullcontext)
        control.setattr(deployments, "vector_index_submit", deployments.vector_index_submit.fn)
        submit = ["vector", "submit", "--only-shard"]
        invalid = CliRunner().invoke(cli.main, [*submit, "1"])
        assert invalid.exit_code == 1 and "shard 1 is absent" in invalid.output
        assert not jobs.submitted and not sink.prepared
        submitted = CliRunner().invoke(cli.main, [*submit, "0"])
        assert submitted.exit_code == 0, (submitted.output, submitted.exception)
    (job,) = jobs.submitted
    reader = gcs.GcsVectorShardReader(store)
    plan = asyncio.run(
        reader.read_generation_manifest(bucket, job.artifacts_prefix, job.generation_id)
    )
    storage = VectorContract.from_dict(plan.contract).collection_spec
    assert (storage.vector_datatype, storage.quantization_bits) == ("turbo8", "2bit")
    assert storage.use_memory_tiers and not storage.quantization_always_ram
    assert storage.id_tracker_memory == "cached"
    config = connect_batch.call_args.args[0]
    assert isinstance(config, batch.VectorBatchConfig) and config.zone == "europe-west4-b"
    group = batch.vector_spec(config, job)["taskGroups"][0]
    assert group["taskCount"] == group["parallelism"] == "1"
    spec = group["taskSpec"]
    args = spec["runnables"][0]["container"]["commands"][1:]
    env = {**spec["environment"]["variables"], "BATCH_TASK_INDEX": "0"}
    rejected = CliRunner().invoke(
        cli.main, args, env={**env, "OKP_QDRANT_URL": "http://qdrant.example:6333"}
    )
    assert rejected.exit_code != 0 and "HTTPS outside localhost" in rejected.output
    result = CliRunner().invoke(cli.main, args, env=env)
    assert result.exit_code == 0, (result.output, result.exception)
    assert sink.points[job.collection][42].payload == {
        "year": 2025,
        "citation_count": 7,
        "has_abstract": True,
        "is_open_access": True,
    }
    receipt = asyncio.run(
        reader.read_shard_receipt(bucket, job.artifacts_prefix, job.generation_id, 0)
    )
    assert receipt and receipt.vectors_generation == generation and receipt.upserted == 1


async def test_pilot_settings_reach_both_qdrant_queries(monkeypatch: pytest.MonkeyPatch) -> None:
    import json
    from functools import partial

    import httpx
    import numpy as np
    from pydantic import ValidationError

    from openknowledge_adapters import qdrant
    from openknowledge_contracts.vectors import collection_name
    from openknowledge_pipelines import bootstrap
    from openknowledge_pipelines.settings import QdrantVectorSettings

    monkeypatch.setenv("OKP_QDRANT_URL", "http://localhost:6333")
    monkeypatch.setenv("OKP_QDRANT_RESCORE_OVERSAMPLING", "16")
    monkeypatch.setenv("OKP_QDRANT_HNSW_EF", "0")
    with pytest.raises(ValidationError, match="qdrant_hnsw_ef"):
        QdrantVectorSettings.model_validate({})
    monkeypatch.setenv("OKP_QDRANT_HNSW_EF", "320")
    settings = QdrantVectorSettings.model_validate({})
    contract = replace(PAPERS_VECTORS, dim=4)
    target = collection_name(contract, generation_id="deadbeef1234")
    queries: list[object] = []

    def respond(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/aliases":
            return httpx.Response(200, json={"result": {"aliases": []}})
        if request.url.path == f"/collections/{target}":
            params = {"vectors": {"size": 4, "distance": "Dot"}}
            return httpx.Response(200, json={"result": {"config": {"params": params}}})
        assert request.url.path == f"/collections/{target}/points/query"
        queries.append(json.loads(request.content)["params"])
        return httpx.Response(200, json={"result": {"points": []}})

    monkeypatch.setattr(
        qdrant, "connect", partial(qdrant.connect, transport=httpx.MockTransport(respond))
    )
    async with bootstrap.open_vector_retriever(
        settings, contract=contract, target=target
    ) as search:
        await search.search_similar(np.ones(4, dtype=np.float32), limit=10)
        await search.recommend([42], limit=10)
    assert queries == [{"hnsw_ef": 320, "quantization": {"rescore": True, "oversampling": 16}}] * 2
