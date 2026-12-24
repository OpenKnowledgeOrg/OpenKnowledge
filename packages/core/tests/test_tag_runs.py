import json
from collections.abc import AsyncGenerator, Sequence
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from openknowledge_core.embedding_runs import (
    ARCHETYPE_V05_S20261120,
    GRANITE_R2_V1,
    TAG_RUNS,
    GpuStats,
    JobLimits,
    JobSummary,
    ReportTags,
    RunRefused,
    ShardTagging,
    TagJob,
    TagReport,
    TagShard,
    TagShards,
    TagSubmission,
    TagValidation,
    ValidateTags,
)
from openknowledge_core.embedding_runs.errors import EncoderUnavailable
from openknowledge_core.embedding_runs.models import (
    Calibration,
    RunPaths,
    TagReceipt,
    TagRunLock,
)
from openknowledge_core.embedding_runs.tags import (
    calibration_sha256,
    calibrations,
    check_tags,
    decide,
    read_pairs,
    tag_table,
    write_tags,
)
from openknowledge_core.ingestion.errors import ObjectChanged
from tests.fakes.ports import PRODUCER, clock
from tests.fakes.tag_runs import (
    BUCKET,
    IMAGE,
    TAG_RUN,
    WIDTH,
    RunStore,
    bundle_config,
    calibration_meta,
    upload_bundle,
    write_input_run,
)

TAGS = ARCHETYPE_V05_S20261120.tags
NR = TAGS.index("non_research")
FILES = {
    "meta.json": json.dumps(calibration_meta(TAGS)).encode(),
    "seed1.pt": b"weights",
    "base/config.json": b"{}",
}


@pytest.fixture(autouse=True)
def tag_run(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(TAG_RUNS, TAG_RUN, bundle_config(FILES))


def paths() -> RunPaths:
    return RunPaths(bucket=BUCKET, run=TAG_RUN)


class Jobs:
    def __init__(self) -> None:
        self.submitted: list[TagJob] = []
        self.active: list[str] = []

    async def submit_tag(self, job: TagJob) -> str:
        self.submitted.append(job)
        return f"jobs/tag-{len(self.submitted)}"

    async def active_tag_jobs(self, run: str) -> list[str]:
        return list(self.active)

    async def describe(self, name: str) -> JobSummary:
        return JobSummary(
            name=name, state="SUCCEEDED", tasks={"SUCCEEDED": 1}, run_seconds=9.0, labels={}
        )


class Classifier:
    """Logits from each text's characters, so a paper's tags never depend on its batch."""

    opened: list[Path] = []

    async def count_tokens(
        self, titles: Sequence[str], abstracts: Sequence[str] | None
    ) -> list[int]:
        texts = (
            titles
            if abstracts is None
            else [t + " " + a for t, a in zip(titles, abstracts, strict=True)]
        )
        return [len(text.split()) + 2 for text in texts]

    async def logits(
        self, titles: Sequence[str], abstracts: Sequence[str] | None
    ) -> npt.NDArray[np.float32]:
        texts = (
            titles
            if abstracts is None
            else [t + " " + a for t, a in zip(titles, abstracts, strict=True)]
        )
        rows = [
            np.random.default_rng(sum(map(ord, text))).standard_normal((len(TAGS), 3))
            for text in texts
        ]
        return np.asarray(rows, dtype=np.float32)

    async def device(self) -> tuple[str, dict[str, str]]:
        return "cpu", {"torch": "test"}

    async def gpu_stats(self) -> GpuStats | None:
        return None


@asynccontextmanager
async def open_classifier(bundle: Path) -> AsyncGenerator[Classifier, None]:
    assert (bundle / "meta.json").exists() and (bundle / "base" / "config.json").exists()
    Classifier.opened.append(bundle)
    yield Classifier()


def submission(store: RunStore, jobs: Jobs) -> TagSubmission:
    return TagSubmission(store, jobs, JobLimits(max_run_seconds=1200, attempts=3), clock)


def tag(
    shards: str, *, digest: str | None = IMAGE, tasks: int = 13, hours: float = 1000
) -> TagShards:
    return TagShards(
        bucket=BUCKET,
        run=TAG_RUN,
        shards=shards,
        image_digest=digest,
        max_tasks=tasks,
        max_vm_hours=hours,
    )


async def run_tasks(store: RunStore, job: TagJob, *, attempt: int = 0) -> None:
    worker = ShardTagging(
        store=store,
        classifier=open_classifier,
        producer=PRODUCER.model_copy(update={"image_digest": job.image_digest}),
        clock=clock,
        attempt=attempt,
        retry_delays=(),
    )
    for shard in job.shards:
        await worker.tag_shard(TagShard(bucket=BUCKET, run=TAG_RUN, shard=shard))


async def ready(shards: int = 10, exported: tuple[int, ...] = (1, 2, 3)) -> RunStore:
    store = RunStore()
    await write_input_run(store, shards, exported)
    upload_bundle(store, TAG_RUN, FILES)
    return store


def test_decisions_follow_the_benchmark_rules() -> None:
    probs = np.full((4, len(TAGS), 3), [0.8, 0.1, 0.1], dtype=np.float32)
    probs[0, 6] = [0.1, 0.2, 0.7]  # empirical main
    probs[0, 5] = [0.3, 0.6, 0.1]  # methodological minor by argmax, any >= 0.5 by thresholds
    probs[1, NR] = [0.1, 0.1, 0.8]  # non_research beats every research tag: alone
    probs[1, 6] = [0.2, 0.2, 0.6]
    probs[2, NR] = [0.2, 0.1, 0.7]  # non_research loses to empirical: dropped
    probs[2, 6] = [0.1, 0.1, 0.8]
    probs[3, 2] = [0.5, 0.2, 0.3]  # no main anywhere: artifact's main probability is highest
    half = Calibration(temperature=1, thr_main=(0.5,) * 9, thr_any=(0.5,) * 9)
    for pred in (decide(probs, NR), decide(probs, NR, half)):
        assert pred[0, 6] == 2 and pred[0, 5] == 1
        assert pred[1, NR] == 2 and (np.delete(pred[1], NR) == 0).all()
        assert pred[2, NR] == 0 and pred[2, 6] == 2
        assert pred[3, 2] == 2 and (pred[3] == 2).sum() == 1
    low = Calibration(temperature=1, thr_main=(0.25,) * 9, thr_any=(0.5,) * 9)
    assert decide(probs, NR, low)[3, 2] == 2 and decide(probs, NR, low)[0, 6] == 2


def test_the_production_run_pins_the_single_seed_bundle_and_reads_granite_inputs() -> None:
    config = ARCHETYPE_V05_S20261120
    assert config.input_run == GRANITE_R2_V1.run
    assert config.input_config_sha256 == GRANITE_R2_V1.sha256
    assert [item.name for item in config.model_files][:2] == ["meta.json", "seed20261120.pt"]
    assert config.tags[-1] == "interpretive" and len(config.tags) == 9
    assert config.sha256 != config.model_copy(update={"max_batch_tokens": 16384}).sha256


def test_calibration_is_held_to_its_hash() -> None:
    config = bundle_config(FILES)
    kinds = calibrations(FILES["meta.json"], config)
    assert kinds["title_only"].temperature == 1.5
    other = calibration_meta(TAGS)
    other["thr_main"] = [0.4] * 9
    with pytest.raises(EncoderUnavailable, match="calibration"):
        calibrations(json.dumps(other).encode(), config)
    assert calibration_sha256(other) != config.calibration_sha256


async def test_first_job_locks_image_and_bundle_generations_then_tasks_tag() -> None:
    store, jobs = await ready(), Jobs()
    result = await submission(store, jobs).tag(tag("1-3"))
    assert result.submitted == (1, 2, 3) and result.worst_vm_hours == round(
        3 * 3 * (1200 / 3600 + 0.1), 2
    )
    lock = TagRunLock.model_validate_json(store.data(paths().lock))
    assert lock.image_digest == IMAGE
    assert lock.model_generations == {name: store.generation(paths().model(name)) for name in FILES}
    await run_tasks(store, jobs.submitted[0], attempt=1)
    table = pq.read_table(pa.BufferReader(store.data(paths().tags(2))))  # pyright: ignore[reportUnknownMemberType]
    rows = table.select(["corpusid", "text_source", "input_kind", "model"]).to_pylist()
    assert [row["corpusid"] - 2 * WIDTH for row in rows] == [1, 2, 3, 5]
    assert [row["text_source"] for row in rows] == [
        "s2_abstract",
        "openalex_abstract",
        "title_only",
        "title_only",
    ]
    assert {row["model"] for row in rows} == {"test-bundle"}
    types = dict(zip(table.schema.names, table.schema.types, strict=True))
    assert types["probs"] == pa.list_(pa.float32(), 27)
    assert types["tags"] == pa.list_(pa.int8(), 9)
    metadata = table.schema.metadata or {}
    assert metadata[b"tags"] == ",".join(TAGS).encode()
    assert metadata[b"calibration_sha256"] == TAG_RUNS[TAG_RUN].calibration_sha256.encode()
    receipt = TagReceipt.model_validate_json(store.data(paths().tag_receipt(2)))
    assert receipt.metrics.attempt == 1 and receipt.rows == 4
    assert receipt.model_generations == lock.model_generations
    assert sum(receipt.check.mains["title_only"].values()) >= 2
    # Rerunning the range submits nothing and a retried task computes nothing.
    again = await submission(store, jobs).tag(tag("1-3", digest=None))
    assert (again.job, again.done) == (None, 3)
    opened = len(Classifier.opened)
    await run_tasks(store, jobs.submitted[0])
    assert len(Classifier.opened) == opened


async def test_the_title_only_calibration_tags_title_only_papers() -> None:
    store, jobs = await ready(), Jobs()
    await submission(store, jobs).tag(tag("1"))
    await run_tasks(store, jobs.submitted[0])
    table = pq.read_table(pa.BufferReader(store.data(paths().tags(1))))  # pyright: ignore[reportUnknownMemberType]
    probs = np.asarray(table.column("probs").to_pylist(), dtype=np.float32).reshape(-1, 9, 3)
    raw = await Classifier().logits(["Title only."], None)
    expected = np.exp(raw / 1.5) / np.exp(raw / 1.5).sum(-1, keepdims=True)
    assert np.allclose(probs[2], expected[0], atol=1e-6)


async def test_submission_refuses_missing_text_bundle_images_and_caps() -> None:
    store, jobs = await ready(exported=(1, 2)), Jobs()
    with pytest.raises(RunRefused, match="no exported text"):
        await submission(store, jobs).tag(tag("1-3"))
    with pytest.raises(RunRefused, match="exceed --max-tasks"):
        await submission(store, jobs).tag(tag("1-2", tasks=1))
    with pytest.raises(RunRefused, match="VM-hours"):
        await submission(store, jobs).tag(tag("1-2", hours=1))
    with pytest.raises(RunRefused, match="--image-digest"):
        await submission(store, jobs).tag(tag("1", digest=None))
    store.remove(paths().model("seed1.pt"))
    with pytest.raises(RunRefused, match="upload the bundle first"):
        await submission(store, jobs).tag(tag("1"))
    assert await store.stat(paths().lock) is None and not jobs.submitted
    upload_bundle(store, TAG_RUN, FILES)
    jobs.active = ["jobs/tag-0"]
    with pytest.raises(RunRefused, match="still active"):
        await submission(store, jobs).tag(tag("1"))
    jobs.active = []
    await submission(store, jobs).tag(tag("1"))
    with pytest.raises(RunRefused, match="locked to"):
        await submission(store, jobs).tag(tag("2", digest="sha256:" + "b" * 64))


async def test_cleaned_up_inputs_block_new_tags_but_keep_done_shards() -> None:
    store, jobs = await ready(exported=(1, 2)), Jobs()
    await submission(store, jobs).tag(tag("1"))
    await run_tasks(store, jobs.submitted[0])
    inputs = RunPaths(bucket=BUCKET, run=GRANITE_R2_V1.run)
    store.remove(inputs.input(1))
    store.remove(inputs.input(2))
    result = await submission(store, jobs).tag(tag("1", digest=None))
    assert result.done == 1 and result.job is None
    with pytest.raises(RunRefused, match="cleanup-inputs only after"):
        await submission(store, jobs).tag(tag("2", digest=None))


async def test_a_task_refuses_a_bundle_file_that_changed(monkeypatch: pytest.MonkeyPatch) -> None:
    store, jobs = await ready(), Jobs()
    await submission(store, jobs).tag(tag("1"))
    upload_bundle(store, TAG_RUN, {"seed1.pt": b"weightz"})
    with pytest.raises(ObjectChanged):
        # The lock pins the generation the first job saw, not the replacement.
        await run_tasks(store, jobs.submitted[0])
    assert await store.stat(paths().tag_receipt(1)) is None


async def test_a_task_refuses_a_bundle_unlike_its_pinned_sha256(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, jobs = await ready(), Jobs()
    await submission(store, jobs).tag(tag("1"))
    config = TAG_RUNS[TAG_RUN]
    files = tuple(
        item.model_copy(update={"sha256": "f" * 64}) if item.name == "seed1.pt" else item
        for item in config.model_files
    )
    pinned = config.model_copy(update={"model_files": files})
    monkeypatch.setitem(TAG_RUNS, TAG_RUN, pinned)
    # A changed config is a new run: the lock of the old one is refused first.
    with pytest.raises(RunRefused, match="changed config"):
        await run_tasks(store, jobs.submitted[0])
    store.remove(paths().lock)
    await submission(store, jobs).tag(tag("1"))
    with pytest.raises(EncoderUnavailable, match="sha256"):
        await run_tasks(store, jobs.submitted[-1])


async def test_a_task_on_another_image_or_without_lock_refuses() -> None:
    store, jobs = await ready(), Jobs()
    worker = ShardTagging(
        store=store, classifier=open_classifier, producer=PRODUCER, clock=clock, retry_delays=()
    )
    with pytest.raises(RunRefused, match="missing"):
        await worker.tag_shard(TagShard(bucket=BUCKET, run=TAG_RUN, shard=1))
    await submission(store, jobs).tag(tag("1"))
    with pytest.raises(RunRefused, match="locked to"):
        await worker.tag_shard(TagShard(bucket=BUCKET, run=TAG_RUN, shard=1))


async def test_report_and_validation_from_receipts() -> None:
    store, jobs = await ready(exported=(1, 2, 3)), Jobs()
    await submission(store, jobs).tag(tag("1-2"))
    await run_tasks(store, jobs.submitted[0])
    failed = await TagValidation(store, clock).validate(
        ValidateTags(bucket=BUCKET, run=TAG_RUN, shards="1-3", name="t")
    )
    assert not failed.passed and "shard 3: ready" in failed.failures[0]
    passed = await TagValidation(store, clock).validate(
        ValidateTags(bucket=BUCKET, run=TAG_RUN, shards="1-2", name="t")
    )
    assert passed.passed
    report = await TagReport(store, jobs, clock).report(
        ReportTags(bucket=BUCKET, run=TAG_RUN, shards="1-3", name="pilot", jobs=("jobs/tag-1",))
    )
    assert (report.shards_done, report.papers) == (2, 8)
    summary = json.loads(store.data(report.json_path))
    assert summary["calibration_sha256"] == TAG_RUNS[TAG_RUN].calibration_sha256
    assert sum(summary["mains_by_text_source"]["s2_abstract"].values()) >= 2


def test_the_check_finds_broken_rules(tmp_path: Path) -> None:
    config = TAG_RUNS[TAG_RUN]
    source = tmp_path / "input.parquet"
    pq.write_table(  # pyright: ignore[reportUnknownMemberType]
        pa.Table.from_pylist(
            [
                {"corpusid": 7, "title": "A", "abstract": "B", "abstract_source": "s2"},
                {"corpusid": 8, "title": "C", "abstract": None, "abstract_source": None},
            ]
        ),
        source,
    )
    pairs = read_pairs(source, 0, WIDTH)
    probs = np.full((2, 9, 3), 1 / 3, dtype=np.float32)
    tuned = np.zeros((2, 9), dtype=np.int8)
    tuned[:, 6] = 2
    tuned[1, NR] = 2  # non_research beside empirical
    out = tmp_path / "tags.parquet"
    write_tags(tag_table(config, pairs, [3, 2], probs, tuned, tuned.copy(), input_sha="x"), out)
    check, problems = check_tags(out, config, 0, WIDTH, pairs.counts())
    assert any("non_research beside" in problem for problem in problems)
    assert check.non_research == 1
    tuned[1, NR] = 0
    probs[0, 0] = [0.5, 0.5, 0.5]
    write_tags(tag_table(config, pairs, [3, 2], probs, tuned, tuned.copy(), input_sha="x"), out)
    _, problems = check_tags(out, config, 0, WIDTH, pairs.counts())
    assert any("sum to 1" in problem for problem in problems)
