import asyncio
import hashlib
import json
import tracemalloc
from collections.abc import AsyncGenerator, Mapping, Sequence
from contextlib import asynccontextmanager
from datetime import timedelta
from pathlib import Path
from uuid import UUID

import numpy as np
import numpy.typing as npt
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from openknowledge_contracts.manifests import ObjectPath, ObjectRef
from openknowledge_core.embedding_runs import (
    GRANITE_R2_V1,
    OPENALEX_TOPIC_V2_R1,
    CleanupInputs,
    EmbedJob,
    EmbedShard,
    EmbedShards,
    EmbedSubmission,
    ExportInputs,
    GpuStats,
    InputCleanup,
    InputExport,
    JobLimits,
    JobSummary,
    PlanRun,
    ReportRun,
    RunPlanner,
    RunRefused,
    RunReport,
    RunValidation,
    ShardEmbedding,
    ValidateRun,
    compact,
    expand,
)
from openknowledge_core.embedding_runs.errors import ShardInvalid
from openknowledge_core.embedding_runs.models import (
    RunPaths,
    ShardPlan,
    VectorReceipt,
    pilot_shards,
    select_shards,
)
from openknowledge_core.embedding_runs.service import bounded
from openknowledge_core.embedding_runs.shards import (
    READ_ROWS,
    batches,
    count_text,
    quantize_int8,
    read_text,
    render,
)
from openknowledge_core.embedding_runs.validation import check_vectors
from openknowledge_core.ingestion.errors import ExportRefused, StoreUnavailable
from openknowledge_core.ingestion.models import ByteStream, LiveTable, StoredObject
from tests.fakes.ports import PRODUCER, FakeApplied, FakeStore, applied_release, clock

BUCKET = "curated"
RUN = "granite-r2-v1"
TOPIC_RUN = "openalex-topic-v2-r1"
IMAGE = "sha256:" + "a" * 64
WIDTH = GRANITE_R2_V1.shard_width
TABLES = ("papers", "paper_abstract_best", "paper_xwalk")
TARGETS = (
    "papers",
    "paper_xwalk",
    "paper_xwalk@openalex_works",
    "paper_abstract_best",
    "paper_abstract_best@openalex_works",
)


class RunStore(FakeStore):
    async def replace(self, path: ObjectPath, data: bytes, *, content_type: str) -> None:
        self.put(path, data)
        self.content_types[str(path)] = content_type

    async def delete(self, path: ObjectPath, generation: int) -> bool:
        stored = self.objects.get(str(path))
        if stored is None or stored.generation != generation:
            return False
        self.remove(path)
        return True


def papers_of(shard: int) -> list[dict[str, object]]:
    """Five papers per shard: an S2 abstract, an OpenAlex one, a title alone, a blank title,
    and a title whose abstract is only whitespace."""
    base = shard * WIDTH
    return [
        {
            "corpusid": base + 1,
            "title": "S2  paper.",
            "abstract": "An s2\\nabstract.",
            "abstract_source": "s2",
        },
        {
            "corpusid": base + 2,
            "title": "OA paper",
            "abstract": "From a work.",
            "abstract_source": "openalex",
        },
        {"corpusid": base + 3, "title": "Title only.", "abstract": None, "abstract_source": None},
        {"corpusid": base + 4, "title": "  ", "abstract": None, "abstract_source": None},
        {"corpusid": base + 5, "title": "Blank abstract", "abstract": " ", "abstract_source": "s2"},
    ]


class Source:
    def __init__(self, shards: int = 10) -> None:
        self.shards = shards
        self.live = {name: LiveTable(UUID(int=n), 5) for n, name in enumerate(TABLES, 1)}
        self.writes: list[str] = []
        self.exported: list[int] = []
        self.change_after: int | None = None
        self.empty: set[int] = set()

    async def live_tables(self) -> dict[str, LiveTable]:
        return dict(self.live)

    async def running_writes(self) -> list[str]:
        return self.writes

    async def newest_papers_release(self) -> str | None:
        return "2026-11-24"

    async def pending_deltas(self) -> list[str]:
        return []

    async def shard_papers(self, width: int) -> tuple[int, dict[int, int]]:
        return self.shards * width - 1, {shard: 5 for shard in range(self.shards)}

    async def input_query(self) -> str:
        return "SELECT 1"

    async def export_inputs(self, start: int, stop: int, file: Path) -> None:
        shard = start // WIDTH
        self.exported.append(shard)
        if self.change_after is not None and len(self.exported) > self.change_after:
            self.live["papers"] = LiveTable(UUID(int=1), 6)
        table = pa.Table.from_pylist(  # pyright: ignore[reportUnknownMemberType]
            [] if shard in self.empty else papers_of(shard),
            schema=pa.schema(
                [
                    ("corpusid", pa.uint64()),
                    ("title", pa.string()),
                    ("abstract", pa.string()),
                    ("abstract_source", pa.string()),
                ]
            ),
        )
        await asyncio.to_thread(pq.write_table, table, file)  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]


def applied_for(source: Source) -> FakeApplied:
    applied = FakeApplied()
    for target in TARGETS:
        record = applied_release(target, "2026-11-24", timedelta(days=1))
        live = source.live[target.partition("@")[0]].uuid
        applied.records.append(record.model_copy(update={"target_uuid": live}))
    return applied


class Jobs:
    def __init__(self) -> None:
        self.submitted: list[EmbedJob] = []
        self.active: list[str] = []

    async def submit_embed(self, job: EmbedJob) -> str:
        self.submitted.append(job)
        return f"jobs/emb-{len(self.submitted)}"

    async def active_embed_jobs(self, run: str) -> list[str]:
        return list(self.active)

    async def describe(self, name: str) -> JobSummary:
        return JobSummary(
            name=name, state="SUCCEEDED", tasks={"SUCCEEDED": 1}, run_seconds=60.0, labels={}
        )


class Encoder:
    loads = 0

    def __init__(self) -> None:
        self.calls: list[int] = []

    async def count_tokens(self, texts: Sequence[str]) -> list[int]:
        return [len(text.split()) + 2 for text in texts]

    async def encode(self, texts: Sequence[str]) -> npt.NDArray[np.float32]:
        self.calls.append(len(texts))
        rows = [np.random.default_rng(sum(map(ord, text))).standard_normal(768) for text in texts]
        return np.asarray(rows, dtype=np.float32).reshape(len(texts), 768)

    async def device(self) -> tuple[str, dict[str, str]]:
        return "cpu", {"torch": "test"}

    async def gpu_stats(self) -> GpuStats | None:
        return None


@asynccontextmanager
async def open_encoder() -> AsyncGenerator[Encoder, None]:
    Encoder.loads += 1
    yield Encoder()


def paths(run: str = RUN) -> RunPaths:
    return RunPaths(bucket=BUCKET, run=run)


async def planned(store: RunStore, source: Source, run: str = RUN) -> None:
    await RunPlanner(store, source, PRODUCER, clock).plan(PlanRun(bucket=BUCKET, run=run))


async def exported(store: RunStore, source: Source, shards: str, run: str = RUN) -> None:
    export = InputExport(
        store=store,
        source=source,
        applied=applied_for(source),
        producer=PRODUCER,
        clock=clock,
        retry_delays=(),
    )
    await export.export(ExportInputs(bucket=BUCKET, run=run, shards=shards))


def submission(store: RunStore, jobs: Jobs) -> EmbedSubmission:
    return EmbedSubmission(store, jobs, JobLimits(max_run_seconds=2700, attempts=3), clock)


def embed(shards: str, *, digest: str | None = IMAGE, tasks: int = 13) -> EmbedShards:
    return EmbedShards(
        bucket=BUCKET,
        run=RUN,
        shards=shards,
        image_digest=digest,
        max_tasks=tasks,
        max_vm_hours=1000,
    )


async def run_tasks(store: RunStore, job: EmbedJob, *, attempt: int = 0) -> None:
    worker = ShardEmbedding(
        store=store,
        encoder=open_encoder,
        producer=PRODUCER.model_copy(update={"image_digest": job.image_digest}),
        clock=clock,
        attempt=attempt,
    )
    for shard in job.shards:
        await worker.embed_shard(EmbedShard(bucket=BUCKET, run=RUN, shard=shard))


def test_the_pilot_is_every_240th_shard_from_15() -> None:
    pilot = pilot_shards(GRANITE_R2_V1, 2960)
    assert pilot == (15, 255, 495, 735, 975, 1215, 1455, 1695, 1935, 2175, 2415, 2655, 2895)
    assert len(select_shards("rest", 2960, pilot)) == 2960 - 13
    assert set(select_shards("rest", 2960, pilot)).isdisjoint(pilot)
    assert select_shards("all", 3, pilot) == (0, 1, 2)
    assert select_shards("5,1-3", 10, ()) == (1, 2, 3, 5)
    with pytest.raises(ValueError, match="within"):
        select_shards("9-10", 10, ())
    with pytest.raises(ValueError, match="pilot, rest, all"):
        select_shards("pilots", 10, ())


def test_compact_shards_round_trip() -> None:
    shards = (0, 1, 2, 3, 5, 7, 8, 100)
    assert compact(shards) == "0-3,5,7-8,100"
    assert expand(compact(shards)) == shards
    assert expand("") == ()


def test_config_hash_is_stable_and_covers_every_field() -> None:
    assert GRANITE_R2_V1.sha256 == GRANITE_R2_V1.model_copy().sha256
    changed = GRANITE_R2_V1.model_copy(update={"precisions": ("int8",)})
    assert changed.sha256 != GRANITE_R2_V1.sha256


async def test_the_granite_config_keeps_its_hash_and_its_plan_reads_back() -> None:
    # The finished run's receipts carry this hash; with another one they would all be refused.
    sha = "b0c6893ef2ad18f5ba107b576ebd7172dab6814d2531a42aebcc6facbc9f2540"
    assert GRANITE_R2_V1.sha256 == sha
    store = RunStore()
    await planned(store, Source())
    plan = ShardPlan.model_validate_json(store.data(paths().plan))
    assert (plan.config, plan.config_sha256) == (GRANITE_R2_V1, sha)


def test_the_topic_config_pins_the_release_and_its_hash_covers_the_rules() -> None:
    files = OPENALEX_TOPIC_V2_R1.files
    assert len({file.name for file in files}) == 20
    assert sum(file.size for file in files) == 15_230_813_049
    for changed in ({"files": files[1:]}, {"paper_rule": "x"}, {"text_rule": "x"}):
        config = OPENALEX_TOPIC_V2_R1.model_copy(update=changed)
        assert config.sha256 != OPENALEX_TOPIC_V2_R1.sha256


def test_topic_text_is_the_release_work_text_without_a_venue() -> None:
    def text(title: str, abstract: str) -> str:
        return render(OPENALEX_TOPIC_V2_R1, title, abstract)

    assert text("A title.", "Two words") == "Title: A title.\nAbstract: Two words\nVenue: (unknown)"
    assert text("A title.", "") == "Title: A title.\nVenue: (unknown)"
    long = "a" * 3999 + "bc"
    assert text("T", long) == "Title: T\nAbstract: " + "a" * 3999 + "b\nVenue: (unknown)"


def test_text_is_rendered_as_the_laptop_benchmark_did() -> None:
    assert render(GRANITE_R2_V1, "A title", "An abstract") == "A title\nAn abstract"
    # A title alone loses the empty abstract's newline and trailing dots, as render_text did.
    assert render(GRANITE_R2_V1, "A title.", "") == "A title"


def test_batches_pad_to_the_token_budget() -> None:
    lengths = [10, 600, 20, 30, 512]
    grouped = batches(lengths, max_tokens=512, budget=1024)
    assert sorted(index for group in grouped for index in group) == [0, 1, 2, 3, 4]
    for group in grouped:
        longest = max(min(lengths[index], 512) for index in group)
        assert longest * len(group) <= 1024 or len(group) == 1


def test_int8_round_trips_within_half_a_step() -> None:
    vectors = np.random.default_rng(1).standard_normal((4, 768)).astype(np.float32)
    vectors[3] = 0
    quantized, scale = quantize_int8(vectors)
    restored = quantized.astype(np.float32) * scale[:, None]
    assert np.abs(restored - vectors).max() <= scale.max() / 2 + 1e-6
    assert scale[3] == 1.0


async def test_plan_is_written_once_and_kept() -> None:
    store, source = RunStore(), Source()
    await planned(store, source)
    plan = json.loads(store.data(paths().plan))
    assert (plan["shards"], plan["config_sha256"]) == (10, GRANITE_R2_V1.sha256)
    source.shards = 20
    await planned(store, source)
    assert json.loads(store.data(paths().plan))["shards"] == 10


async def test_export_counts_text_sources_and_skips_receipted_shards() -> None:
    store, source = RunStore(), Source()
    await planned(store, source)
    await exported(store, source, "1,2")
    receipt = json.loads(store.data(paths().input_receipt(1)))
    assert receipt["rows_by_text_source"] == {
        "s2_abstract": 1,
        "openalex_abstract": 1,
        "title_only": 2,
    }
    assert (receipt["rows"], receipt["empty_titles"]) == (5, 1)
    assert receipt["releases"]["papers"] == "2026-11-24"
    await exported(store, source, "all")
    assert source.exported == [1, 2, 0, 3, 4, 5, 6, 7, 8, 9]


async def test_a_topic_run_is_planned_and_exported_under_its_own_config(tmp_path: Path) -> None:
    store, source, topic = RunStore(), Source(), paths(TOPIC_RUN)
    await planned(store, source, TOPIC_RUN)
    plan = ShardPlan.model_validate_json(store.data(topic.plan))
    assert (plan.config, plan.shards) == (OPENALEX_TOPIC_V2_R1, 10)
    await exported(store, source, "1", TOPIC_RUN)
    receipt = json.loads(store.data(topic.input_receipt(1)))
    assert (receipt["run"], receipt["config_sha256"]) == (TOPIC_RUN, OPENALEX_TOPIC_V2_R1.sha256)
    assert receipt["query_sha256"] == hashlib.sha256(b"SELECT 1").hexdigest()
    assert (receipt["rows"], receipt["empty_titles"]) == (5, 1)
    shard = tmp_path / "shard.parquet"
    shard.write_bytes(store.data(topic.input(1)))
    assert read_text(shard, OPENALEX_TOPIC_V2_R1, WIDTH, 2 * WIDTH).texts == (
        "Title: S2 paper.\nAbstract: An s2\\nabstract.\nVenue: (unknown)",
        "Title: OA paper\nAbstract: From a work.\nVenue: (unknown)",
        "Title: Title only.\nVenue: (unknown)",
        "Title: Blank abstract\nVenue: (unknown)",
    )


def test_the_commands_of_embedding_runs_refuse_a_topic_run() -> None:
    topic = {"bucket": BUCKET, "run": TOPIC_RUN}
    named = {**topic, "shards": "all", "name": "all"}
    for kind, values in (
        (EmbedShards, {**topic, "shards": "all", "max_tasks": 1, "max_vm_hours": 1}),
        (EmbedShard, {**topic, "shard": 0}),
        (ReportRun, named),
        (ValidateRun, named),
        (CleanupInputs, topic),
    ):
        with pytest.raises(ValueError, match=f"no run '{TOPIC_RUN}'; known runs: {RUN}"):
            kind.model_validate(values)


async def test_export_stops_without_a_receipt_when_a_table_changes() -> None:
    store, source = RunStore(), Source()
    await planned(store, source)
    source.change_after = 1
    with pytest.raises(ExportRefused, match="changed during the export"):
        await exported(store, source, "0-2")
    assert str(paths().input_receipt(0)) in store.objects
    assert str(paths().input_receipt(1)) not in store.objects


async def test_continuing_after_the_pilot_embeds_only_the_rest() -> None:
    store, source, jobs = RunStore(), Source(), Jobs()
    await planned(store, source)
    await exported(store, source, "3,7")
    first = await submission(store, jobs).embed(embed("3,7"))
    assert first.submitted == (3, 7)
    await run_tasks(store, jobs.submitted[0])

    await exported(store, source, "all")
    # No digest: the run's lock supplies it, so the rest runs on the pilot's image.
    rest = await submission(store, jobs).embed(embed("all", digest=None, tasks=8))
    assert rest.submitted == (0, 1, 2, 4, 5, 6, 8, 9)
    assert rest.done == 2
    assert jobs.submitted[1].image_digest == IMAGE
    assert jobs.submitted[1].phase == "rest"
    assert jobs.submitted[0].phase == "rest"  # 3 and 7 are not this small plan's pilot


async def test_embed_refuses_another_image_missing_inputs_and_caps() -> None:
    store, source, jobs = RunStore(), Source(), Jobs()
    await planned(store, source)
    await exported(store, source, "0-1")
    with pytest.raises(RunRefused, match="first job needs --image-digest"):
        await submission(store, jobs).embed(embed("0", digest=None))
    with pytest.raises(RunRefused, match="no valid inputs"):
        await submission(store, jobs).embed(embed("0-2"))
    await submission(store, jobs).embed(embed("0"))
    with pytest.raises(RunRefused, match="locked to"):
        await submission(store, jobs).embed(embed("1", digest="sha256:" + "b" * 64))
    with pytest.raises(RunRefused, match="exceed --max-tasks"):
        await submission(store, jobs).embed(embed("0-1", tasks=1))
    capped = EmbedShards(
        bucket=BUCKET, run=RUN, shards="0-1", max_tasks=5, max_vm_hours=1, image_digest=None
    )
    with pytest.raises(RunRefused, match="VM-hours at worst"):
        await submission(store, jobs).embed(capped)
    jobs.active = ["jobs/running"]
    with pytest.raises(RunRefused, match="still active"):
        await submission(store, jobs).embed(embed("1"))


async def test_a_receipt_of_another_config_is_refused() -> None:
    store, source, jobs = RunStore(), Source(), Jobs()
    await planned(store, source)
    await exported(store, source, "0")
    receipt = json.loads(store.data(paths().input_receipt(0)))
    receipt["config_sha256"] = "f" * 64
    store.put(paths().input_receipt(0), json.dumps(receipt).encode())
    with pytest.raises(RunRefused, match="a changed config needs a new run"):
        await submission(store, jobs).embed(embed("0"))


async def test_a_task_writes_vectors_with_provenance_then_its_receipt() -> None:
    store, source, jobs = RunStore(), Source(), Jobs()
    await planned(store, source)
    await exported(store, source, "4")
    await submission(store, jobs).embed(embed("4"))
    await run_tasks(store, jobs.submitted[0], attempt=1)
    path = paths().vectors(4)
    table = pq.read_table(pa.BufferReader(store.data(path)))  # pyright: ignore[reportUnknownMemberType]
    rows = table.select(["corpusid", "text_source", "input_kind", "abstract_source"]).to_pylist()
    base = 4 * WIDTH
    assert rows == [
        {
            "corpusid": base + 1,
            "text_source": "s2_abstract",
            "input_kind": "title_abstract",
            "abstract_source": "s2",
        },
        {
            "corpusid": base + 2,
            "text_source": "openalex_abstract",
            "input_kind": "title_abstract",
            "abstract_source": "openalex",
        },
        {
            "corpusid": base + 3,
            "text_source": "title_only",
            "input_kind": "title_only",
            "abstract_source": None,
        },
        {
            "corpusid": base + 5,
            "text_source": "title_only",
            "input_kind": "title_only",
            "abstract_source": None,
        },
    ]
    types = dict(zip(table.schema.names, table.schema.types, strict=True))
    assert types["vector_fp16"] == pa.list_(pa.float16(), 768)
    assert table.schema.metadata is not None
    assert table.schema.metadata[b"config_sha256"] == GRANITE_R2_V1.sha256.encode()
    receipt = VectorReceipt.model_validate_json(store.data(paths().vector_receipt(4)))
    assert receipt.metrics.attempt == 1
    assert receipt.rows_by_text_source == {
        "s2_abstract": 1,
        "openalex_abstract": 1,
        "title_only": 2,
    }
    # A retried task finds the receipt and computes nothing.
    again = ShardEmbedding(
        store=store,
        encoder=open_encoder,
        producer=PRODUCER.model_copy(update={"image_digest": IMAGE}),
        clock=clock,
    )
    result = await again.embed_shard(EmbedShard(bucket=BUCKET, run=RUN, shard=4))
    assert result.skipped


async def test_a_task_on_another_image_refuses() -> None:
    store, source, jobs = RunStore(), Source(), Jobs()
    await planned(store, source)
    await exported(store, source, "0")
    await submission(store, jobs).embed(embed("0"))
    job = jobs.submitted[0].model_copy(update={"image_digest": "sha256:" + "c" * 64})
    with pytest.raises(RunRefused, match="locked to"):
        await run_tasks(store, job)


async def test_report_validation_and_cleanup_of_a_whole_run() -> None:
    store, source, jobs = RunStore(), Source(shards=3), Jobs()
    await planned(store, source)
    await exported(store, source, "all")
    await submission(store, jobs).embed(embed("all"))
    await run_tasks(store, jobs.submitted[0])

    # Batch checks the vectors. The control VM must not pull shard data back for validation.
    store.reads.clear()
    report = await RunReport(store, jobs, clock).report(
        ReportRun(bucket=BUCKET, run=RUN, shards="all", name="pilot", jobs=("jobs/emb-1",))
    )
    assert (report.shards_done, report.papers) == (3, 12)
    summary = json.loads(store.data(report.json_path))
    assert summary["rows_by_text_source"] == {
        "s2_abstract": 3,
        "openalex_abstract": 3,
        "title_only": 6,
    }
    assert summary["jobs"][0]["state"] == "SUCCEEDED"

    with pytest.raises(RunRefused, match="validate --shards all"):
        await InputCleanup(store).cleanup(CleanupInputs(bucket=BUCKET, run=RUN))
    checked = await RunValidation(store, clock).validate(
        ValidateRun(bucket=BUCKET, run=RUN, shards="all", name="all")
    )
    assert checked.passed, checked.failures
    cleaned = await InputCleanup(store).cleanup(CleanupInputs(bucket=BUCKET, run=RUN))
    assert cleaned.deleted == 3
    assert str(paths().input(0)) not in store.objects
    assert str(paths().input_receipt(0)) in store.objects
    # Receipts alone still carry reports and validation once the text is gone.
    again = await RunValidation(store, clock).validate(
        ValidateRun(bucket=BUCKET, run=RUN, shards="all", name="after")
    )
    assert again.passed, again.failures
    assert not any(path.endswith(".parquet") for path in store.reads)


async def test_the_task_check_finds_provenance_that_disagrees(tmp_path: Path) -> None:
    store, source, jobs = RunStore(), Source(shards=1), Jobs()
    await planned(store, source)
    await exported(store, source, "all")
    await submission(store, jobs).embed(embed("all"))
    await run_tasks(store, jobs.submitted[0])
    receipt = VectorReceipt.model_validate_json(store.data(paths().vector_receipt(0)))
    assert receipt.check.int8_cosine_min is not None
    assert receipt.check.int8_cosine_min >= 0.999
    table = pq.read_table(pa.BufferReader(store.data(paths().vectors(0))))  # pyright: ignore[reportUnknownMemberType]
    labels = pa.array(["s2_abstract"] * table.num_rows, pa.string())
    broken = tmp_path / "broken.parquet"
    pq.write_table(table.set_column(1, "text_source", labels), broken)  # pyright: ignore[reportUnknownMemberType]
    _, problems = check_vectors(broken, GRANITE_R2_V1, 0, WIDTH, dict(receipt.rows_by_text_source))
    assert any("openalex" in problem or "title_only" in problem for problem in problems)


async def test_exporting_again_after_cleanup_keeps_finished_shards_done() -> None:
    store, source, jobs = RunStore(), Source(shards=3), Jobs()
    await planned(store, source)
    await exported(store, source, "all")
    await submission(store, jobs).embed(embed("all"))
    await run_tasks(store, jobs.submitted[0])
    await RunValidation(store, clock).validate(
        ValidateRun(bucket=BUCKET, run=RUN, shards="all", name="all")
    )
    await InputCleanup(store).cleanup(CleanupInputs(bucket=BUCKET, run=RUN))
    before = list(source.exported)
    await exported(store, source, "all")
    assert source.exported == before
    again = await submission(store, jobs).embed(embed("all", digest=None))
    assert (again.job, again.submitted, again.done) == (None, (), 3)
    report = await RunReport(store, jobs, clock).report(
        ReportRun(bucket=BUCKET, run=RUN, shards="all", name="after")
    )
    assert report.shards_done == 3


async def test_a_refused_first_embed_locks_no_image() -> None:
    store, source, jobs = RunStore(), Source(), Jobs()
    await planned(store, source)
    await exported(store, source, "0-1")
    for refused in (embed("0-2"), embed("0-1", tasks=1)):
        with pytest.raises(RunRefused):
            await submission(store, jobs).embed(refused)
        assert str(paths().lock) not in store.objects
    await submission(store, jobs).embed(embed("0-1", digest="sha256:" + "b" * 64))
    assert json.loads(store.data(paths().lock))["image_digest"] == "sha256:" + "b" * 64


class FlakyStore(RunStore):
    """Answers the first ``failures`` reads and writes with a transient error."""

    def __init__(self, failures: int) -> None:
        super().__init__()
        self.failures = failures

    def _blip(self) -> None:
        if self.failures:
            self.failures -= 1
            raise StoreUnavailable("GCS answered HTTP 503; rerun later")

    async def open_read(self, ref: ObjectRef) -> ByteStream:
        self._blip()
        return await super().open_read(ref)

    async def replace_file(
        self, path: ObjectPath, file: Path, *, content_type: str
    ) -> StoredObject:
        self._blip()
        return await super().replace_file(path, file, content_type=content_type)

    async def replace(self, path: ObjectPath, data: bytes, *, content_type: str) -> None:
        self._blip()
        await super().replace(path, data, content_type=content_type)


async def test_a_task_retries_transient_gcs_errors() -> None:
    store, source, jobs = FlakyStore(0), Source(shards=1), Jobs()
    await planned(store, source)
    await exported(store, source, "all")
    await submission(store, jobs).embed(embed("all"))
    store.failures = 3
    worker = ShardEmbedding(
        store=store,
        encoder=open_encoder,
        producer=PRODUCER.model_copy(update={"image_digest": IMAGE}),
        clock=clock,
        retry_delays=(0.0, 0.0, 0.0),
    )
    result = await worker.embed_shard(EmbedShard(bucket=BUCKET, run=RUN, shard=0))
    assert not result.skipped
    assert str(paths().vector_receipt(0)) in store.objects


async def test_a_skipped_shard_loads_no_model_and_the_load_is_timed() -> None:
    store, source, jobs = RunStore(), Source(shards=1), Jobs()
    await planned(store, source)
    await exported(store, source, "all")
    await submission(store, jobs).embed(embed("all"))
    Encoder.loads = 0
    await run_tasks(store, jobs.submitted[0])
    assert Encoder.loads == 1
    receipt = VectorReceipt.model_validate_json(store.data(paths().vector_receipt(0)))
    metrics = receipt.metrics
    assert metrics.wall_seconds >= metrics.load_seconds + metrics.encode_seconds
    await run_tasks(store, jobs.submitted[0])
    assert Encoder.loads == 1


async def test_shards_without_text_get_no_task_but_count_as_finished() -> None:
    store, source, jobs = RunStore(), Source(shards=3), Jobs()
    source.empty = {1}
    await planned(store, source)
    await exported(store, source, "all")
    result = await submission(store, jobs).embed(embed("all"))
    assert (result.submitted, result.empty) == ((0, 2), 1)
    await run_tasks(store, jobs.submitted[0])
    checked = await RunValidation(store, clock).validate(
        ValidateRun(bucket=BUCKET, run=RUN, shards="all", name="all")
    )
    assert checked.passed, checked.failures


async def test_receipt_checks_run_concurrently_and_keep_order() -> None:
    running = 0
    peak = 0

    async def slow(item: int) -> int:
        nonlocal running, peak
        running += 1
        peak = max(peak, running)
        await asyncio.sleep(0.01)
        running -= 1
        return item * 2

    assert await bounded(range(10), slow, limit=4) == [item * 2 for item in range(10)]
    assert peak == 4


def write_input(file: Path, rows: Sequence[Mapping[str, object]]) -> None:
    schema = pa.schema(
        [
            ("corpusid", pa.uint64()),
            ("title", pa.string()),
            ("abstract", pa.string()),
            ("abstract_source", pa.string()),
        ]
    )
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), file)  # pyright: ignore[reportUnknownMemberType]


def test_counting_a_shard_streams_and_agrees_with_reading_it(tmp_path: Path) -> None:
    file = tmp_path / "shard.parquet"
    rows = [
        {
            "corpusid": 1000 + index,
            "title": f"Title {index}" if index % 7 else " ",
            "abstract": "word " * 300 if index % 3 == 0 else None,
            "abstract_source": "openalex" if index % 3 == 0 else None,
        }
        for index in range(60_000)
    ]
    write_input(file, rows)
    tracemalloc.start()
    counted = count_text(file, GRANITE_R2_V1, 0, WIDTH)
    _, counting_peak = tracemalloc.get_traced_memory()
    tracemalloc.reset_peak()
    text = read_text(file, GRANITE_R2_V1, 0, WIDTH)
    _, reading_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert counted.counts() == text.counts()
    assert counted.empty_titles == text.empty_titles
    # Counting holds one batch of rows, reading every text.
    assert counting_peak * 3 < reading_peak


def test_counting_finds_disorder_across_batches(tmp_path: Path) -> None:
    file = tmp_path / "shard.parquet"
    rows: list[dict[str, object]] = [
        {"corpusid": index, "title": "t", "abstract": None, "abstract_source": None}
        for index in range(READ_ROWS + 5)
    ]
    rows[READ_ROWS + 2]["corpusid"] = 3
    write_input(file, rows)
    with pytest.raises(ShardInvalid, match="out of order"):
        count_text(file, GRANITE_R2_V1, 0, WIDTH)
