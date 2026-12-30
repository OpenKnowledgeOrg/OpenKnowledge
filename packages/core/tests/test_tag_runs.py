import asyncio
import json
from collections.abc import AsyncGenerator, Callable, Sequence
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from openknowledge_contracts.manifests import ObjectPath
from openknowledge_core.embedding_runs import (
    ARCHETYPE_V05_R1,
    GRANITE_R2_V1,
    TAG_RUNS,
    CleanupInputs,
    GpuStats,
    InputCleanup,
    JobLimits,
    JobSummary,
    ReportTags,
    RunRefused,
    RunValidation,
    ShardInvalid,
    ShardTagging,
    TagJob,
    TagReport,
    TagShard,
    TagShards,
    TagSubmission,
    TagValidation,
    ValidateRun,
    ValidateTags,
    tagging,
)
from openknowledge_core.embedding_runs.errors import EncoderUnavailable
from openknowledge_core.embedding_runs.models import (
    Calibration,
    InputReceipt,
    RunPaths,
    TagReceipt,
    TagRunLock,
)
from openknowledge_core.embedding_runs.tagging import merge_gpu
from openknowledge_core.embedding_runs.tags import (
    calibration,
    calibration_sha256,
    check_origin,
    check_tags,
    confidence,
    decide,
    read_pairs,
    tag_table,
    write_tags,
)
from openknowledge_core.ingestion.errors import (
    ArchiveConflict,
    BatchRejected,
    BatchRequestRejected,
    BatchUnavailable,
    ObjectChanged,
    StoreUnavailable,
)
from openknowledge_core.ingestion.models import StoredObject
from tests.fakes import tag_runs
from tests.fakes.embedding_run import put_vectors, raw_vectors
from tests.fakes.ports import PRODUCER, clock
from tests.fakes.tag_runs import (
    BUCKET,
    IMAGE,
    TA_ID,
    TAG_RUN,
    TITLE_ID,
    WIDTH,
    RunStore,
    bundle_config,
    calibration_meta,
    input_paths,
    upload_bundles,
    write_input_run,
)

TAGS = ARCHETYPE_V05_R1.tags
NR = TAGS.index("non_research")
TA = {
    "meta.json": json.dumps(calibration_meta(TAGS)).encode(),
    "seed1.pt": b"weights",
    "base/config.json": b"{}",
}
TITLE = {
    "meta.json": json.dumps(calibration_meta(TAGS, "seed2.pt", 2.0)).encode(),
    "seed2.pt": b"title weights",
    "base/config.json": b"{}",
}
BUNDLES = {TA_ID: TA, TITLE_ID: TITLE}


@pytest.fixture(autouse=True)
def tag_run(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(TAG_RUNS, TAG_RUN, bundle_config(TA, TITLE))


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


def _texts(titles: Sequence[str], abstracts: Sequence[str] | None) -> list[str]:
    if abstracts is None:
        return list(titles)
    return [f"{t} {a}" for t, a in zip(titles, abstracts, strict=True)]


class Classifier:
    """Logits from each text's characters, so a paper's tags never depend on its batch."""

    opened: list[tuple[str, int]] = []

    def __init__(self, salt: int) -> None:
        self.salt = salt

    async def count_tokens(
        self, titles: Sequence[str], abstracts: Sequence[str] | None
    ) -> list[int]:
        return [len(text.split()) + 2 for text in _texts(titles, abstracts)]

    async def logits(
        self, titles: Sequence[str], abstracts: Sequence[str] | None
    ) -> npt.NDArray[np.float32]:
        rows = [
            np.random.default_rng(sum(map(ord, text)) + self.salt).standard_normal((len(TAGS), 3))
            for text in _texts(titles, abstracts)
        ]
        return np.asarray(rows, dtype=np.float32)

    async def device(self) -> tuple[str, dict[str, str]]:
        return "cpu", {"torch": "test"}

    async def gpu_stats(self) -> GpuStats | None:
        return None


@asynccontextmanager
async def open_classifier(bundle: Path, max_tokens: int) -> AsyncGenerator[Classifier, None]:
    assert (bundle / "meta.json").exists() and (bundle / "base" / "config.json").exists()
    Classifier.opened.append((bundle.name, max_tokens))
    yield Classifier(salt=0 if bundle.name == TA_ID else 1000)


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


def worker(
    store: RunStore, image: str = IMAGE, attempt: int = 0, delays: Sequence[float] = ()
) -> ShardTagging:
    return ShardTagging(
        store=store,
        classifier=open_classifier,
        producer=PRODUCER.model_copy(update={"image_digest": image}),
        clock=clock,
        attempt=attempt,
        retry_delays=delays,
    )


async def run_tasks(store: RunStore, job: TagJob, *, attempt: int = 0) -> None:
    for shard in job.shards:
        await worker(store, job.image_digest, attempt).tag_shard(
            TagShard(bucket=BUCKET, run=TAG_RUN, shard=shard)
        )


async def ready(exported: tuple[int, ...] = (1, 2, 3)) -> RunStore:
    store = RunStore()
    await write_input_run(store, 10, exported)
    upload_bundles(store, TAG_RUN, BUNDLES)
    return store


def read(store: RunStore, shard: int) -> pa.Table:
    return pq.read_table(pa.BufferReader(store.data(paths().tags(shard))))  # pyright: ignore[reportUnknownMemberType]


def test_decisions_follow_the_benchmark_rules() -> None:
    probs = np.full((6, len(TAGS), 3), [0.8, 0.1, 0.1], dtype=np.float32)
    probs[0, 6] = [0.1, 0.2, 0.7]  # empirical main
    probs[0, 5] = [0.3, 0.6, 0.1]  # methodological minor by argmax, any >= 0.5 by thresholds
    probs[1, NR] = [0.1, 0.1, 0.8]  # non_research beats every research tag: alone
    probs[1, 6] = [0.2, 0.2, 0.6]
    probs[2, NR] = [0.2, 0.1, 0.7]  # non_research loses to empirical: dropped
    probs[2, 6] = [0.1, 0.1, 0.8]
    probs[3, 2] = [0.5, 0.2, 0.3]  # no main anywhere: artifact's main probability is highest
    # No main anywhere, non_research's p(main) highest and opinion minor: non_research alone.
    probs[4] = [0.98, 0.01, 0.01]
    probs[4, NR] = [0.45, 0.20, 0.35]
    probs[4, 3] = [0.20, 0.60, 0.20]
    # No main anywhere, non_research and interpretive tie on p(main): interpretive.
    probs[5, NR] = [0.6, 0.1, 0.3]
    probs[5, 8] = [0.6, 0.1, 0.3]
    half = Calibration(temperature=1, thr_main=(0.5,) * 9, thr_any=(0.5,) * 9)
    felix = Calibration(temperature=1, thr_main=(0.5,) * 9, thr_any=(0.6,) * 9)
    for pred in (decide(probs, NR), decide(probs, NR, half), decide(probs, NR, felix)):
        assert pred[0, 6] == 2 and pred[0, 5] == 1
        assert pred[1, NR] == 2 and (np.delete(pred[1], NR) == 0).all()
        assert pred[2, NR] == 0 and pred[2, 6] == 2
        assert pred[3, 2] == 2 and (pred[3] == 2).sum() == 1
        assert pred[4, NR] == 2 and (np.delete(pred[4], NR) == 0).all()
        assert pred[5, NR] == 0 and pred[5, 8] == 2 and (pred[5] == 2).sum() == 1
        # What check_tags holds every row to: a main, and non_research only alone.
        assert (pred == 2).any(axis=1).all()
        beside = (pred[:, NR] == 2) & (np.delete(pred, NR, axis=1) > 0).any(axis=1)
        assert not beside.any()
    # Confidence: the lowest p(main) among the argmax mains.
    assert np.allclose(confidence(probs, decide(probs, NR)), [0.7, 0.8, 0.8, 0.3, 0.35, 0.3])


def test_the_production_run_uses_one_classifier_per_input_kind() -> None:
    config = ARCHETYPE_V05_R1
    assert (config.run, config.corpus_release) == ("archetype-v05-r1", "ok-corpus-2026-12-08")
    assert config.input_run == GRANITE_R2_V1.run
    assert config.input_config_sha256 == GRANITE_R2_V1.sha256
    ta, title = config.classifier_for("title_abstract"), config.classifier_for("title_only")
    assert (ta.classifier_id, ta.max_tokens) == ("v05_production_seed20261120", 512)
    assert (title.classifier_id, title.max_tokens) == ("v05_title_production_seed20261119", 64)
    assert ta.weights_sha256 != title.weights_sha256
    assert (config.unsure_below, config.unsure_input_kinds) == (0.9, ("title_only",))
    assert config.sha256 != config.model_copy(update={"unsure_below": 0.8}).sha256


def test_calibration_is_held_to_its_hash() -> None:
    config = TAG_RUNS[TAG_RUN]
    title = config.classifier_for("title_only")
    assert calibration(TITLE["meta.json"], title, config).temperature == 2.0
    assert (
        calibration(TA["meta.json"], config.classifier_for("title_abstract"), config).temperature
        == 1.0
    )
    other = calibration_meta(TAGS, "seed2.pt", 2.0)
    other["thr_main_title"] = [0.4] * 9
    with pytest.raises(EncoderUnavailable, match="calibration"):
        calibration(json.dumps(other).encode(), title, config)
    assert calibration_sha256(other) != title.calibration_sha256
    with pytest.raises(EncoderUnavailable, match="weights differ"):
        calibration(
            TA["meta.json"],
            title.model_copy(
                update={"calibration_sha256": calibration_sha256(calibration_meta(TAGS))}
            ),
            config,
        )


async def test_every_row_names_its_classifier_corpus_and_run() -> None:
    store, jobs = await ready(), Jobs()
    result = await submission(store, jobs).tag(tag("1-3"))
    assert result.submitted == (1, 2, 3)
    assert result.worst_vm_hours == round(3 * 3 * (1200 / 3600 + 0.1), 2)
    lock = TagRunLock.model_validate_json(store.data(paths().lock))
    assert lock.model_generations == {
        f"{cid}/{name}": store.generation(paths().model(cid, name))
        for cid, files in BUNDLES.items()
        for name in files
    }
    Classifier.opened.clear()
    await run_tasks(store, jobs.submitted[0], attempt=1)
    # Per shard, each classifier is loaded once, with its own token limit.
    assert Classifier.opened[:2] == [(TA_ID, 512), (TITLE_ID, 64)]
    rows = read(store, 2).to_pylist()
    config = TAG_RUNS[TAG_RUN]
    assert [row["corpusid"] - 2 * WIDTH for row in rows] == [1, 2, 3, 5]
    assert [row["classifier_id"] for row in rows] == [TA_ID, TA_ID, TITLE_ID, TITLE_ID]
    for row in rows:
        spec = config.classifier_for(row["input_kind"])
        assert row["tag_run"] == TAG_RUN and row["corpus_release"] == "ok-corpus-2026-12-08"
        assert row["weights_sha256"] == spec.weights_sha256
        assert row["calibration_sha256"] == spec.calibration_sha256
        assert row["created_at"] == clock()
        assert row["main_tags"] == [TAGS[j] for j, v in enumerate(row["tags_argmax"]) if v == 2]
        p_main = [row["probs"][3 * j + 2] for j, v in enumerate(row["tags_argmax"]) if v == 2]
        assert row["confidence"] == pytest.approx(min(p_main))
        assert row["unsure"] == (row["input_kind"] == "title_only" and row["confidence"] < 0.9)
    metadata = read(store, 2).schema.metadata or {}
    assert metadata[b"tag_run"] == TAG_RUN.encode()
    assert {c["classifier_id"] for c in json.loads(metadata[b"classifiers"])} == {TA_ID, TITLE_ID}
    receipt = TagReceipt.model_validate_json(store.data(paths().tag_receipt(2)))
    assert receipt.metrics.attempt == 1 and receipt.rows == 4
    assert receipt.corpus_release == "ok-corpus-2026-12-08"
    assert receipt.input_releases["papers"] == "2026-12-08"
    assert receipt.check.classifiers[TA_ID].rows == 2
    assert receipt.check.classifiers[TITLE_ID].rows == 2
    assert receipt.check.classifiers[TITLE_ID].unsure == sum(
        row["unsure"] for row in rows if row["classifier_id"] == TITLE_ID
    )
    # Rerunning the range submits nothing and a retried task computes nothing.
    again = await submission(store, jobs).tag(tag("1-3", digest=None))
    assert (again.job, again.done) == (None, 3)
    opened = len(Classifier.opened)
    await run_tasks(store, jobs.submitted[0])
    assert len(Classifier.opened) == opened


async def test_title_only_papers_use_the_title_classifier_and_its_calibration() -> None:
    store, jobs = await ready(), Jobs()
    await submission(store, jobs).tag(tag("1"))
    await run_tasks(store, jobs.submitted[0])
    probs = np.asarray(read(store, 1).column("probs").to_pylist(), dtype=np.float32)
    raw = await Classifier(salt=1000).logits(["Title only."], None)
    expected = np.exp(raw / 2.0) / np.exp(raw / 2.0).sum(-1, keepdims=True)
    assert np.allclose(probs[2].reshape(9, 3), expected[0], atol=1e-6)


async def test_a_finished_shard_is_never_written_again() -> None:
    store, jobs = await ready(), Jobs()
    await submission(store, jobs).tag(tag("1-2"))
    await run_tasks(store, jobs.submitted[0])
    receipt = store.data(paths().tag_receipt(1))
    # Someone replaces the tags object: the shard is stale, never redone under this run.
    store.put(paths().tags(1), b"other")
    with pytest.raises(RunRefused, match="start a new tag run"):
        await submission(store, jobs).tag(tag("1-2", digest=None))
    with pytest.raises(RunRefused, match="never overwrites"):
        await worker(store).tag_shard(TagShard(bucket=BUCKET, run=TAG_RUN, shard=1))
    assert store.data(paths().tag_receipt(1)) == receipt
    summary = await TagValidation(store, clock).validate(
        ValidateTags(bucket=BUCKET, run=TAG_RUN, shards="1-2", name="t")
    )
    assert not summary.passed and "stale" in summary.failures[0]


async def test_two_overlapping_attempts_on_one_shard_leave_it_done() -> None:
    store, jobs = await ready(), Jobs()
    await submission(store, jobs).tag(tag("1"))
    command = TagShard(bucket=BUCKET, run=TAG_RUN, shard=1)
    results = await asyncio.gather(
        worker(store).tag_shard(command), worker(store, attempt=1).tag_shard(command)
    )
    # One attempt writes the receipt; the other finds it naming the one tags object.
    assert [result.skipped for result in results].count(False) == 1
    receipt = TagReceipt.model_validate_json(store.data(paths().tag_receipt(1)))
    assert receipt.tags.generation == store.generation(paths().tags(1))
    again = await submission(store, jobs).tag(tag("1", digest=None))
    assert (again.job, again.done) == (None, 1)
    summary = await TagValidation(store, clock).validate(
        ValidateTags(bucket=BUCKET, run=TAG_RUN, shards="1", name="t")
    )
    assert summary.passed


async def test_tags_left_by_a_preempted_attempt_get_their_receipt() -> None:
    store, jobs = await ready(), Jobs()
    await submission(store, jobs).tag(tag("1"))
    await run_tasks(store, jobs.submitted[0])
    left = store.generation(paths().tags(1))
    rows = read(store, 1)
    # As if the attempt was preempted after its upload and before its receipt.
    store.remove(paths().tag_receipt(1))
    await run_tasks(store, jobs.submitted[0], attempt=1)
    assert store.generation(paths().tags(1)) == left
    receipt = TagReceipt.model_validate_json(store.data(paths().tag_receipt(1)))
    assert receipt.tags.generation == left and receipt.metrics.attempt == 1
    assert receipt.created_at == rows.column("created_at")[0].as_py()
    assert receipt.check.classifiers[TITLE_ID].rows == 2
    summary = await TagValidation(store, clock).validate(
        ValidateTags(bucket=BUCKET, run=TAG_RUN, shards="1", name="t")
    )
    assert summary.passed


async def test_a_leftover_tags_object_that_fails_its_check_is_kept_and_named() -> None:
    store, jobs = await ready(), Jobs()
    await submission(store, jobs).tag(tag("1"))
    junk = store.put(paths().tags(1), b"junk")
    with pytest.raises(ShardInvalid, match=f"delete that generation .*#{junk}"):
        await run_tasks(store, jobs.submitted[0])
    assert store.data(paths().tags(1)) == b"junk"
    assert await store.stat(paths().tag_receipt(1)) is None
    # The documented way out: delete that generation, then the shard is tagged as usual.
    assert await store.delete(paths().tags(1), junk)
    await run_tasks(store, jobs.submitted[0], attempt=1)
    receipt = TagReceipt.model_validate_json(store.data(paths().tag_receipt(1)))
    assert receipt.tags.generation == store.generation(paths().tags(1))


@pytest.mark.parametrize("change", ["same IDs, other text", "a shifted ID"])
async def test_a_leftover_tags_object_of_another_input_is_not_adopted(
    monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    store, jobs = await ready(), Jobs()
    await submission(store, jobs).tag(tag("1"))
    await run_tasks(store, jobs.submitted[0])
    left = store.generation(paths().tags(1))
    store.remove(paths().tag_receipt(1))
    original = tag_runs.papers_of

    def exported_again(shard: int) -> list[dict[str, object]]:
        rows = original(shard)
        if change == "a shifted ID":
            rows[0]["corpusid"] = shard * WIDTH  # still inside the shard, the same counts
        else:
            rows[0]["title"] = "Another S2 paper."
        return rows

    monkeypatch.setattr(tag_runs, "papers_of", exported_again)
    await write_input_run(store, 10, (1,))
    with pytest.raises(ShardInvalid, match=f"input_sha .*delete that generation .*#{left}"):
        await run_tasks(store, jobs.submitted[0], attempt=1)
    assert store.generation(paths().tags(1)) == left
    assert await store.stat(paths().tag_receipt(1)) is None


async def test_a_leftover_tags_object_with_malformed_columns_is_not_adopted() -> None:
    store, jobs = await ready(), Jobs()
    await submission(store, jobs).tag(tag("1"))
    await run_tasks(store, jobs.submitted[0])
    table = read(store, 1)
    store.remove(paths().tag_receipt(1))
    store.remove(paths().tags(1))
    ids = pa.array([str(value) for value in table.column("corpusid").to_pylist()], pa.string())
    sink = pa.BufferOutputStream()
    pq.write_table(table.set_column(0, "corpusid", ids), sink)  # pyright: ignore[reportUnknownMemberType]
    left = store.put(paths().tags(1), sink.getvalue().to_pybytes())
    with pytest.raises(ShardInvalid, match=f"delete that generation .*#{left}"):
        await run_tasks(store, jobs.submitted[0], attempt=1)
    assert await store.stat(paths().tag_receipt(1)) is None


@pytest.mark.parametrize(
    "change",
    [
        {"rows": 5},
        {"image_digest": "sha256:" + "b" * 64},
        {"model_generations": {"other/file": 1}},
        {"input_releases": {"papers": "2026-12-15"}},
        {"shard": 2},
    ],
)
async def test_a_receipt_that_appeared_meanwhile_must_agree_on_more_than_its_tags(
    change: dict[str, object],
) -> None:
    store, jobs = await ready(), Jobs()
    await submission(store, jobs).tag(tag("1"))
    await run_tasks(store, jobs.submitted[0])
    found = TagReceipt.model_validate_json(store.data(paths().tag_receipt(1)))
    store.remove(paths().tag_receipt(1))
    # Another writer's receipt, naming the same input and tags object, appears at create.
    other = found.model_copy(update=change).model_dump_json().encode()
    store.appears_before_create[str(paths().tag_receipt(1))] = other
    with pytest.raises(ArchiveConflict, match="kept as it is"):
        await run_tasks(store, jobs.submitted[0], attempt=1)
    assert store.data(paths().tag_receipt(1)) == other


async def test_a_receipt_that_differs_only_in_timings_is_accepted() -> None:
    store, jobs = await ready(), Jobs()
    await submission(store, jobs).tag(tag("1"))
    await run_tasks(store, jobs.submitted[0])
    found = TagReceipt.model_validate_json(store.data(paths().tag_receipt(1)))
    store.remove(paths().tag_receipt(1))
    metrics = found.metrics.model_copy(update={"wall_seconds": 99.0, "attempt": 0})
    other = found.model_copy(update={"metrics": metrics}).model_dump_json().encode()
    store.appears_before_create[str(paths().tag_receipt(1))] = other
    result = await worker(store, attempt=1).tag_shard(TagShard(bucket=BUCKET, run=TAG_RUN, shard=1))
    assert result.skipped and store.data(paths().tag_receipt(1)) == other


async def test_shards_outside_the_plan_are_refused_by_every_tag_command() -> None:
    store, jobs = await ready(), Jobs()
    with pytest.raises(RunRefused, match="not within the plan's shards 0-9"):
        await submission(store, jobs).tag(tag("10"))
    with pytest.raises(RunRefused, match="not within the plan's shards"):
        await TagValidation(store, clock).validate(
            ValidateTags(bucket=BUCKET, run=TAG_RUN, shards="5-12", name="t")
        )
    with pytest.raises(RunRefused, match="not within the plan's shards"):
        await TagReport(store, jobs, clock).report(
            ReportTags(bucket=BUCKET, run=TAG_RUN, shards="99", name="t")
        )
    assert not jobs.submitted


async def test_text_from_outside_the_frozen_corpus_is_refused() -> None:
    store, jobs = RunStore(), Jobs()
    await write_input_run(store, 10, (1,), releases={"papers": "2026-12-15"})
    upload_bundles(store, TAG_RUN, BUNDLES)
    with pytest.raises(RunRefused, match="outside the frozen corpus ok-corpus-2026-12-08"):
        await submission(store, jobs).tag(tag("1"))
    assert not jobs.submitted


async def test_submission_refuses_missing_text_bundles_images_and_caps() -> None:
    store, jobs = await ready(exported=(1, 2)), Jobs()
    with pytest.raises(RunRefused, match="no exported text"):
        await submission(store, jobs).tag(tag("1-3"))
    with pytest.raises(RunRefused, match="exceed --max-tasks"):
        await submission(store, jobs).tag(tag("1-2", tasks=1))
    with pytest.raises(RunRefused, match="VM-hours"):
        await submission(store, jobs).tag(tag("1-2", hours=1))
    with pytest.raises(RunRefused, match="--image-digest"):
        await submission(store, jobs).tag(tag("1", digest=None))
    store.remove(paths().model(TITLE_ID, "seed2.pt"))
    with pytest.raises(RunRefused, match="upload the bundles first"):
        await submission(store, jobs).tag(tag("1"))
    assert await store.stat(paths().lock) is None and not jobs.submitted
    upload_bundles(store, TAG_RUN, BUNDLES)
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


async def test_cleanup_of_the_input_run_waits_for_the_tag_runs_full_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Only the test's tag run reads granite-r2-v1 here.
    monkeypatch.delitem(TAG_RUNS, ARCHETYPE_V05_R1.run)
    store, jobs = RunStore(), Jobs()
    await write_input_run(store, 3, (0, 1, 2))
    upload_bundles(store, TAG_RUN, BUNDLES)
    cleanup = CleanupInputs(bucket=BUCKET, run=GRANITE_R2_V1.run)
    with pytest.raises(RunRefused, match=f"tag run {TAG_RUN} still reads"):
        await InputCleanup(store).cleanup(cleanup)
    await submission(store, jobs).tag(tag("0-1"))
    await run_tasks(store, jobs.submitted[0])
    some = await TagValidation(store, clock).validate(
        ValidateTags(bucket=BUCKET, run=TAG_RUN, shards="0-1", name="all")
    )
    assert some.passed
    with pytest.raises(RunRefused, match=f"tag run {TAG_RUN} still reads"):
        await InputCleanup(store).cleanup(cleanup)
    inputs = RunPaths(bucket=BUCKET, run=GRANITE_R2_V1.run)
    assert all([await store.stat(inputs.input(shard)) is not None for shard in range(3)])
    await submission(store, jobs).tag(tag("2", digest=None))
    await run_tasks(store, jobs.submitted[1])
    full = await TagValidation(store, clock).validate(
        ValidateTags(bucket=BUCKET, run=TAG_RUN, shards="all", name="all")
    )
    assert full.passed
    # A tag receipt removed after that validation: the shard needs its text again.
    receipt = store.data(paths().tag_receipt(1))
    store.remove(paths().tag_receipt(1))
    with pytest.raises(RunRefused, match=f"tag run {TAG_RUN}'s shard 1 is ready and changed"):
        await InputCleanup(store).cleanup(cleanup)
    # And a tags object replaced after it: the shard is stale.
    store.put(paths().tag_receipt(1), receipt)
    tags = store.data(paths().tags(2))
    store.put(paths().tags(2), tags)
    with pytest.raises(RunRefused, match=f"tag run {TAG_RUN}'s shard 2 is stale"):
        await InputCleanup(store).cleanup(cleanup)
    assert all([await store.stat(inputs.input(shard)) is not None for shard in range(3)])
    await store.delete(paths().tags(2), store.generation(paths().tags(2)))
    store.remove(paths().tag_receipt(2))
    await run_tasks(store, jobs.submitted[1], attempt=1)
    again = await TagValidation(store, clock).validate(
        ValidateTags(bucket=BUCKET, run=TAG_RUN, shards="all", name="all")
    )
    assert again.passed
    # The tag run no longer holds the text back; the input run's own validation still does.
    with pytest.raises(RunRefused, match="okp embeddings validate --shards all"):
        await InputCleanup(store).cleanup(cleanup)


class LiveJobs(Jobs):
    """Batch as two commands see it: each call takes a moment, and a submitted job is active."""

    async def active_tag_jobs(self, run: str) -> list[str]:
        await asyncio.sleep(0)
        return await super().active_tag_jobs(run)

    async def submit_tag(self, job: TagJob) -> str:
        await asyncio.sleep(0)
        name = await super().submit_tag(job)
        self.active.append(name)
        return name


@pytest.mark.parametrize("second", ["1-3", "2"])
async def test_two_simultaneous_tag_commands_submit_one_job(second: str) -> None:
    store, jobs = await ready(), LiveJobs()
    # The run is locked already, so run.json no longer keeps the second command out.
    await submission(store, jobs).tag(tag("1"))
    await run_tasks(store, jobs.submitted[0])
    jobs.active.clear()
    results = await asyncio.gather(
        submission(store, jobs).tag(tag("1-3", digest=None)),
        submission(store, jobs).tag(tag(second, digest=None)),
        return_exceptions=True,
    )
    assert [job.shards for job in jobs.submitted[1:]] == [(2, 3)]
    (refused,) = [result for result in results if isinstance(result, BaseException)]
    assert isinstance(refused, RunRefused) and "another tag command" in str(refused)
    assert await store.stat(paths().claim) is None


async def test_a_refused_tag_command_gives_its_claim_back() -> None:
    store, jobs = await ready(), Jobs()
    with pytest.raises(RunRefused, match="exceed --max-tasks"):
        await submission(store, jobs).tag(tag("1-2", tasks=1))
    assert await store.stat(paths().claim) is None
    assert (await submission(store, jobs).tag(tag("1-2"))).job is not None


@pytest.mark.parametrize(
    ("error", "kept"),
    [
        (BatchUnavailable("unconfirmed"), True),
        (BatchRejected("HTTP 501"), True),  # a server error: the job may exist
        (BatchRequestRejected("HTTP 403"), False),
    ],
)
async def test_only_a_refused_request_gives_the_claim_back(error: Exception, kept: bool) -> None:
    class Failing(Jobs):
        async def submit_tag(self, job: TagJob) -> str:
            raise error

    store, jobs = await ready(), Jobs()
    with pytest.raises(type(error)):
        await submission(store, Failing()).tag(tag("1"))
    found = await store.stat(paths().claim)
    assert (found is not None) == kept
    if found is not None:
        with pytest.raises(RunRefused, match=f"submission.json#{found.ref.generation}"):
            await submission(store, jobs).tag(tag("1", digest=None))
        assert not jobs.submitted
        # The documented way out.
        assert await store.delete(paths().claim, found.ref.generation)
    assert (await submission(store, jobs).tag(tag("1", digest=None))).job is not None


@pytest.mark.parametrize("damage", [b"{", b"", b'{"run": 1}', b"\xff"])
async def test_a_damaged_claim_is_refused_with_the_way_to_clear_it(damage: bytes) -> None:
    store, jobs = await ready(), Jobs()
    held = store.put(paths().claim, damage)
    with pytest.raises(RunRefused, match=f"gcloud storage rm .*submission.json#{held}"):
        await submission(store, jobs).tag(tag("1"))
    assert not jobs.submitted and store.generation(paths().claim) == held
    assert await store.delete(paths().claim, held)
    assert (await submission(store, jobs).tag(tag("1"))).job is not None


async def test_a_claim_that_cannot_be_deleted_leaves_the_submission_standing() -> None:
    class Sticky(RunStore):
        failing = True

        async def delete(self, path: ObjectPath, generation: int) -> bool:
            if self.failing:
                raise StoreUnavailable("HTTP 503")
            return await super().delete(path, generation)

    store, jobs = Sticky(), Jobs()
    await write_input_run(store, 10, (1, 2))
    upload_bundles(store, TAG_RUN, BUNDLES)
    assert (await submission(store, jobs).tag(tag("1"))).job == "jobs/tag-1"
    held = store.generation(paths().claim)
    with pytest.raises(RunRefused, match=f"submission.json#{held}"):
        await submission(store, jobs).tag(tag("2", digest=None))
    store.failing = False
    assert await store.delete(paths().claim, held)
    assert (await submission(store, jobs).tag(tag("2", digest=None))).job == "jobs/tag-2"


@pytest.mark.parametrize("during", ["active_tag_jobs", "submit_tag"])
async def test_a_command_cancelled_while_it_submits_keeps_its_claim(during: str) -> None:
    """Before the request no job can exist, so the claim goes; from then on it stays."""
    reached = asyncio.Event()

    class Hanging(Jobs):
        async def active_tag_jobs(self, run: str) -> list[str]:
            return await self._hang("active_tag_jobs") or []

        async def submit_tag(self, job: TagJob) -> str:
            await self._hang("submit_tag")
            return await super().submit_tag(job)

        async def _hang(self, call: str) -> None:
            if call == during:
                reached.set()
                await asyncio.Event().wait()

    store = await ready()
    command = asyncio.create_task(submission(store, Hanging()).tag(tag("1")))
    await reached.wait()
    command.cancel()
    with pytest.raises(asyncio.CancelledError):
        await command
    assert (await store.stat(paths().claim) is not None) == (during == "submit_tag")


@pytest.mark.parametrize("replaced", [False, True])
async def test_a_later_job_is_refused_once_a_locked_bundle_file_is_gone(replaced: bool) -> None:
    store, jobs = await ready(), Jobs()
    await submission(store, jobs).tag(tag("1"))
    await run_tasks(store, jobs.submitted[0])
    weights = paths().model(TITLE_ID, "seed2.pt")
    locked = store.generation(weights)
    store.remove(weights)
    if replaced:  # the same bytes again, but tasks read only the locked generation
        upload_bundles(store, TAG_RUN, {TITLE_ID: {"seed2.pt": TITLE["seed2.pt"]}})
    with pytest.raises(RunRefused, match=f"seed2.pt#{locked} is (missing|now generation)"):
        await submission(store, jobs).tag(tag("1-2", digest=None))
    assert len(jobs.submitted) == 1
    # With nothing left to submit there is nothing to refuse.
    assert (await submission(store, jobs).tag(tag("1", digest=None))).done == 1


@pytest.mark.parametrize("column", ["tags_tuned", "tags_argmax"])
async def test_a_leftover_whose_decisions_do_not_follow_is_not_adopted(column: str) -> None:
    store, jobs = await ready(), Jobs()
    await submission(store, jobs).tag(tag("1"))
    await run_tasks(store, jobs.submitted[0])
    table = read(store, 1)
    receipt = json.loads(store.data(paths().tag_receipt(1)))
    # Another decision that obeys every rule: one main, another tag than the paper's.
    rows = table.to_pylist()
    main = next(j for j in range(len(TAGS)) if j != NR and rows[0][column][j] != 2)
    rows[0][column] = [2 if j == main else 0 for j in range(len(TAGS))]
    if column == "tags_argmax":  # with every column that is derived from it
        rows[0]["main_tags"], rows[0]["minor_tags"] = [TAGS[main]], []
        rows[0]["confidence"] = rows[0]["probs"][3 * main + 2]
    changed = pa.Table.from_pylist(rows, schema=table.schema)
    sink = pa.BufferOutputStream()
    pq.write_table(changed, sink)  # pyright: ignore[reportUnknownMemberType]
    store.remove(paths().tag_receipt(1))
    left = store.put(paths().tags(1), sink.getvalue().to_pybytes())
    with pytest.raises(ShardInvalid, match=f"{column} of 1 papers do not follow.*#{left}"):
        await run_tasks(store, jobs.submitted[0], attempt=1)
    assert await store.stat(paths().tag_receipt(1)) is None
    # The same file with its own decisions is adopted, so the probabilities survive the file.
    sink = pa.BufferOutputStream()
    pq.write_table(table, sink)  # pyright: ignore[reportUnknownMemberType]
    left = store.put(paths().tags(1), sink.getvalue().to_pybytes())
    await run_tasks(store, jobs.submitted[0], attempt=1)
    found = json.loads(store.data(paths().tag_receipt(1)))
    assert found["tags"]["generation"] == left and found["check"] == receipt["check"]


def _another_release(receipt: dict[str, Any]) -> None:
    receipt["corpus_release"] = "ok-corpus-2026-01-01"


def _another_calibration(receipt: dict[str, Any]) -> None:
    receipt["check"]["classifiers"][TITLE_ID]["calibration_sha256"] = "f" * 64


def _other_classifier_rows(receipt: dict[str, Any]) -> None:
    receipt["check"]["classifiers"][TA_ID]["rows"] += 1


def _other_sources(receipt: dict[str, Any]) -> None:
    receipt["rows_by_text_source"]["s2_abstract"] -= 1
    receipt["rows_by_text_source"]["title_only"] += 1


def _other_rows(receipt: dict[str, Any]) -> None:
    receipt["rows"] += 1


def _another_shard(receipt: dict[str, Any]) -> None:
    receipt["shard"] = 0


def _other_input_releases(receipt: dict[str, Any]) -> None:
    receipt["input_releases"]["papers"] = "2026-12-15"


def _probabilities_off(receipt: dict[str, Any]) -> None:
    receipt["check"]["probability_sum_error_max"] = 0.5


def _an_unknown_classifier(receipt: dict[str, Any]) -> None:
    uses = receipt["check"]["classifiers"]
    uses["another_classifier"] = uses[TA_ID]


@pytest.mark.parametrize(
    ("edit", "problem"),
    [
        (_another_release, "corpus release ok-corpus-2026-01-01"),
        (_another_calibration, f"{TITLE_ID} differs"),
        (_other_classifier_rows, f"{TA_ID} rows disagree"),
        (_other_sources, "rows by text source disagree"),
        (_other_rows, "shard 1 is done and changed"),
        (_another_shard, "its tag receipt is shard 0's"),
        (_other_input_releases, "input releases disagree"),
        (_probabilities_off, "probabilities sum to 1 within 5.00e-01"),
        (_an_unknown_classifier, "tagged by another_classifier too"),
    ],
)
async def test_cleanup_repeats_the_receipt_checks_before_it_deletes(
    monkeypatch: pytest.MonkeyPatch, edit: Callable[[dict[str, Any]], None], problem: str
) -> None:
    monkeypatch.delitem(TAG_RUNS, ARCHETYPE_V05_R1.run)
    store, jobs = RunStore(), Jobs()
    await write_input_run(store, 3, (0, 1, 2), empty=(2,))
    upload_bundles(store, TAG_RUN, BUNDLES)
    await submission(store, jobs).tag(tag("all"))
    await run_tasks(store, jobs.submitted[0])
    command = ValidateTags(bucket=BUCKET, run=TAG_RUN, shards="all", name="all")
    assert (await TagValidation(store, clock).validate(command)).passed
    # The receipt is edited after the validation; it still names the same input and tags object.
    receipt = json.loads(store.data(paths().tag_receipt(1)))
    edit(receipt)
    store.put(paths().tag_receipt(1), json.dumps(receipt).encode())
    cleanup = CleanupInputs(bucket=BUCKET, run=GRANITE_R2_V1.run)
    with pytest.raises(RunRefused, match=f"{problem}.*tag-validate --run {TAG_RUN}"):
        await InputCleanup(store).cleanup(cleanup)
    assert not (await TagValidation(store, clock).validate(command)).passed


async def test_a_task_refuses_a_bundle_file_that_changed() -> None:
    store, jobs = await ready(), Jobs()
    await submission(store, jobs).tag(tag("1"))
    upload_bundles(store, TAG_RUN, {TITLE_ID: {"seed2.pt": b"other weights"}})
    with pytest.raises(ObjectChanged):
        # The lock pins the generation the first job saw, not the replacement.
        await run_tasks(store, jobs.submitted[0])
    assert await store.stat(paths().tag_receipt(1)) is None


async def test_a_task_refuses_a_bundle_unlike_its_pinned_sha256(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, jobs = await ready(), Jobs()
    config = TAG_RUNS[TAG_RUN]
    title = config.classifier_for("title_only")
    files = tuple(
        item.model_copy(update={"sha256": "f" * 64}) if item.name == "seed2.pt" else item
        for item in title.files
    )
    pinned = config.model_copy(
        update={"classifiers": (config.classifiers[0], title.model_copy(update={"files": files}))}
    )
    monkeypatch.setitem(TAG_RUNS, TAG_RUN, pinned)
    with pytest.raises(RunRefused, match="has sha256"):
        await submission(store, jobs).tag(tag("1"))
    assert await store.stat(paths().lock) is None and not jobs.submitted
    # A lock made without that check (by hand, say) still stops the task before it loads.
    generations = {
        f"{spec.classifier_id}/{item.name}": store.generation(
            paths().model(spec.classifier_id, item.name)
        )
        for spec in pinned.classifiers
        for item in spec.files
    }
    lock = TagRunLock(
        run=TAG_RUN,
        config_sha256=pinned.sha256,
        image_digest=IMAGE,
        model_generations=generations,
        locked_at=clock(),
    )
    store.put(paths().lock, lock.model_dump_json().encode())
    job = TagJob(run=TAG_RUN, bucket=BUCKET, shards=(1,), image_digest=IMAGE, phase="rest")
    with pytest.raises(EncoderUnavailable, match="sha256"):
        await run_tasks(store, job)


async def test_the_lock_refuses_swapped_bundle_files_of_the_same_size() -> None:
    store, jobs = await ready(), Jobs()
    # Both weights files of the real bundles have the same size; only their content differs.
    swapped = b"x" * len(TITLE["seed2.pt"])
    upload_bundles(store, TAG_RUN, {TITLE_ID: {"seed2.pt": swapped}})
    with pytest.raises(RunRefused, match="upload the right file"):
        await submission(store, jobs).tag(tag("1"))
    assert await store.stat(paths().lock) is None and not jobs.submitted
    # Uploading the right file is then enough: nothing was locked to the wrong one.
    upload_bundles(store, TAG_RUN, {TITLE_ID: {"seed2.pt": TITLE["seed2.pt"]}})
    result = await submission(store, jobs).tag(tag("1"))
    assert result.job is not None
    await run_tasks(store, jobs.submitted[0])
    assert await store.stat(paths().tag_receipt(1)) is not None


async def test_a_task_on_another_image_or_without_lock_refuses() -> None:
    store, jobs = await ready(), Jobs()
    other = ShardTagging(
        store=store, classifier=open_classifier, producer=PRODUCER, clock=clock, retry_delays=()
    )
    with pytest.raises(RunRefused, match="missing"):
        await other.tag_shard(TagShard(bucket=BUCKET, run=TAG_RUN, shard=1))
    await submission(store, jobs).tag(tag("1"))
    with pytest.raises(RunRefused, match="locked to"):
        await other.tag_shard(TagShard(bucket=BUCKET, run=TAG_RUN, shard=1))


async def _both_runs_validated(monkeypatch: pytest.MonkeyPatch) -> RunStore:
    """An embedding run and the one tag run that reads it, both finished and validated."""
    monkeypatch.delitem(TAG_RUNS, ARCHETYPE_V05_R1.run)
    store, jobs = RunStore(), Jobs()
    await write_input_run(store, 3, (0, 1, 2), empty=(2,))
    upload_bundles(store, TAG_RUN, BUNDLES)
    await submission(store, jobs).tag(tag("all"))
    await run_tasks(store, jobs.submitted[0])
    inputs = input_paths()
    for shard in (0, 1):
        source = InputReceipt.model_validate_json(store.data(inputs.input_receipt(shard)))
        ids = [int(row["corpusid"]) for row in read(store, shard).to_pylist()]
        await put_vectors(store, inputs, source, dict(zip(ids, raw_vectors(len(ids)), strict=True)))
    tagged = ValidateTags(bucket=BUCKET, run=TAG_RUN, shards="all", name="all")
    assert (await TagValidation(store, clock).validate(tagged)).passed
    embedded = ValidateRun(bucket=BUCKET, run=GRANITE_R2_V1.run, shards="all", name="all")
    assert (await RunValidation(store, clock).validate(embedded)).passed
    return store


async def _inputs_left(store: RunStore) -> int:
    return sum([await store.stat(input_paths().input(shard)) is not None for shard in range(3)])


CLEANUP = CleanupInputs(bucket=BUCKET, run=GRANITE_R2_V1.run)


async def test_cleanup_deletes_the_text_once_both_runs_are_validated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = await _both_runs_validated(monkeypatch)
    before = set(store.objects)
    assert await _inputs_left(store) == 3
    assert (await InputCleanup(store).cleanup(CLEANUP)).deleted == 3
    # The exported text goes, and nothing else.
    assert before - set(store.objects) == {str(input_paths().input(shard)) for shard in range(3)}
    # Both runs still validate from their receipts, and a second cleanup finds nothing to delete.
    tagged = ValidateTags(bucket=BUCKET, run=TAG_RUN, shards="all", name="all")
    assert (await TagValidation(store, clock).validate(tagged)).passed
    assert (await InputCleanup(store).cleanup(CLEANUP)).deleted == 0


async def test_cleanup_refuses_tags_whose_run_lock_is_gone(monkeypatch: pytest.MonkeyPatch) -> None:
    store = await _both_runs_validated(monkeypatch)
    # Without run.json nothing holds the receipts to one image and one set of model objects.
    receipt = json.loads(store.data(paths().tag_receipt(1)))
    receipt["image_digest"] = "sha256:" + "c" * 64
    store.put(paths().tag_receipt(1), json.dumps(receipt).encode())
    store.remove(paths().lock)
    with pytest.raises(RunRefused, match="has tags, but .*run.json is missing"):
        await InputCleanup(store).cleanup(CLEANUP)
    assert await _inputs_left(store) == 3
    with pytest.raises(RunRefused, match="run.json is missing"):
        await TagValidation(store, clock).validate(
            ValidateTags(bucket=BUCKET, run=TAG_RUN, shards="1", name="t")
        )


def _become(data: bytes) -> Callable[[bytes], bytes]:
    return lambda _: data


def _cut_short(data: bytes) -> bytes:
    return data[:-40]


@pytest.mark.parametrize("change", ["receipt removed", "tags removed", "tags replaced"])
async def test_cleanup_keeps_the_text_of_a_shard_whose_tags_change_while_it_runs(
    monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    store = await _both_runs_validated(monkeypatch)
    embedding_report = str(input_paths().report("validation-all.json"))
    stat = store.stat

    async def stat_and_change(path: ObjectPath) -> StoredObject | None:
        # The embedding run's validation is read last, after every shard's tags were checked.
        if str(path) == embedding_report:
            if change == "receipt removed":
                store.remove(paths().tag_receipt(1))
            elif change == "tags removed":
                store.remove(paths().tags(1))
            else:
                store.put(paths().tags(1), store.data(paths().tags(1)))
        return await stat(path)

    monkeypatch.setattr(store, "stat", stat_and_change)
    with pytest.raises(RunRefused, match="shard 1 is (ready|stale) and changed.*text is kept"):
        await InputCleanup(store).cleanup(CLEANUP)
    assert await stat(input_paths().input(1)) is not None


async def test_cleanup_refuses_a_tag_run_this_image_does_not_know(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = await _both_runs_validated(monkeypatch)
    # An image from before the tag run, or from after it left the registry.
    config = TAG_RUNS[TAG_RUN]
    monkeypatch.delitem(TAG_RUNS, TAG_RUN)
    with pytest.raises(RunRefused, match=f"tag run {TAG_RUN} reads this run's text.*rm .*00.json#"):
        await InputCleanup(store).cleanup(CLEANUP)
    assert await _inputs_left(store) == 3
    # An image that knows it checks it instead.
    monkeypatch.setitem(TAG_RUNS, TAG_RUN, config)
    assert (await InputCleanup(store).cleanup(CLEANUP)).deleted == 3


async def test_cleanup_goes_on_once_an_abandoned_tag_runs_entry_is_deleted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = await _both_runs_validated(monkeypatch)
    monkeypatch.delitem(TAG_RUNS, TAG_RUN)
    entry = input_paths().reader(0)
    assert await store.delete(entry, store.generation(entry))
    assert (await InputCleanup(store).cleanup(CLEANUP)).deleted == 3


async def test_every_tag_run_is_registered_once_under_its_input_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    other = "archetype-other"
    monkeypatch.setitem(TAG_RUNS, other, bundle_config(TA, TITLE, other))
    store, jobs = await ready(), Jobs()
    for shards in ("1", "2"):
        await submission(store, jobs).tag(tag(shards))
        await run_tasks(store, jobs.submitted[-1])
    # A run tagged before entries existed gets its own from its next validation.
    await TagValidation(store, clock).validate(
        ValidateTags(bucket=BUCKET, run=other, shards="1", name="t")
    )
    found = [reader for reader, _ in await tagging.tag_readers(store, input_paths())]
    assert [(reader.run, reader.input_run) for reader in found] == [
        (TAG_RUN, GRANITE_R2_V1.run),
        (other, GRANITE_R2_V1.run),
    ]
    # A free slot in between hides no entry, and a damaged entry stops a cleanup.
    store.remove(input_paths().reader(0))
    found = [reader.run for reader, _ in await tagging.tag_readers(store, input_paths())]
    assert found == [other]
    store.put(input_paths().reader(5), b"{")
    with pytest.raises(ShardInvalid, match="05.json is not a valid TagReader"):
        await tagging.tag_readers(store, input_paths())


def _edited(**change: object) -> Callable[[bytes], bytes]:
    return lambda data: json.dumps(json.loads(data) | change).encode()


@pytest.mark.parametrize(
    "damage",
    [
        _become(b"{"),
        _become(b"[]"),
        _become(b"\xff"),
        _cut_short,
        _edited(shards=None),
        _edited(shards=[0, 1, "x"]),
        _edited(checks=["shard 0"]),
        _edited(checks=None),
        _edited(passed="true"),
        _edited(failures=["shard 1: ready"]),
        _edited(checks=[]),
    ],
)
async def test_cleanup_refuses_a_damaged_tag_validation(
    monkeypatch: pytest.MonkeyPatch, damage: Callable[[bytes], bytes]
) -> None:
    store = await _both_runs_validated(monkeypatch)
    path = paths().report("validation-all.json")
    store.put(path, damage(store.data(path)))
    with pytest.raises(RunRefused, match="missing, failed or damaged.*tag-validate"):
        await InputCleanup(store).cleanup(CLEANUP)
    assert await _inputs_left(store) == 3


@pytest.mark.parametrize("shard", [1, 2])
async def test_validation_holds_the_input_receipts_rows_to_its_counts(shard: int) -> None:
    store, jobs = RunStore(), Jobs()
    await write_input_run(store, 3, (0, 1, 2), empty=(2,))
    upload_bundles(store, TAG_RUN, BUNDLES)
    await submission(store, jobs).tag(tag("all"))
    await run_tasks(store, jobs.submitted[0])
    source = json.loads(store.data(input_paths().input_receipt(shard)))
    source["rows"] += 7
    store.put(input_paths().input_receipt(shard), json.dumps(source).encode())
    found = await TagValidation(store, clock).validate(
        ValidateTags(bucket=BUCKET, run=TAG_RUN, shards="all", name="t")
    )
    assert found.failures == (f"shard {shard}: input receipt rows disagree with its counts",)


async def _with_a_leftover(change: Callable[[pa.Table], pa.Table]) -> tuple[RunStore, TagJob, int]:
    """Shard 1 tagged but without its receipt, and its tags file changed."""
    store, jobs = await ready(), Jobs()
    await submission(store, jobs).tag(tag("1"))
    await run_tasks(store, jobs.submitted[0])
    sink = pa.BufferOutputStream()
    pq.write_table(change(read(store, 1)), sink)  # pyright: ignore[reportUnknownMemberType]
    store.remove(paths().tag_receipt(1))
    return store, jobs.submitted[0], store.put(paths().tags(1), sink.getvalue().to_pybytes())


@pytest.mark.parametrize("column", ["tags_argmax", "tags_tuned"])
async def test_a_leftover_with_nulls_in_its_decisions_is_not_adopted(column: str) -> None:
    def nulls(table: pa.Table) -> pa.Table:
        rows = table.to_pylist()
        rows[0][column] = [value or None for value in rows[0][column]]  # read as 0 if let through
        return pa.Table.from_pylist(rows, schema=table.schema)

    store, job, left = await _with_a_leftover(nulls)
    with pytest.raises(ShardInvalid, match=f"holds nulls.*delete that generation .*#{left}"):
        await run_tasks(store, job, attempt=1)
    assert await store.stat(paths().tag_receipt(1)) is None


@pytest.mark.parametrize("key", ["corpus_release", "classifiers", "model_revision", "unsure_rule"])
async def test_a_leftover_with_other_metadata_is_not_adopted(key: str) -> None:
    def edited(table: pa.Table) -> pa.Table:
        metadata = dict(table.schema.metadata or {})
        return table.replace_schema_metadata(metadata | {key.encode(): b"other"})

    store, job, left = await _with_a_leftover(edited)
    with pytest.raises(ShardInvalid, match=f"metadata {key} is 'other'.*#{left}"):
        await run_tasks(store, job, attempt=1)
    assert await store.stat(paths().tag_receipt(1)) is None


async def test_a_leftover_pyarrow_cannot_read_is_named_with_its_repair(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unsupported(*_: object) -> list[str]:
        raise pa.ArrowNotImplementedError("unsupported encoding")

    store, job, left = await _with_a_leftover(lambda table: table)
    monkeypatch.setattr(tagging, "check_origin", unsupported)
    with pytest.raises(ShardInvalid, match=f"unsupported encoding.*delete that .*#{left}"):
        await run_tasks(store, job, attempt=1)


async def test_a_lost_reply_and_a_failed_read_still_find_the_own_receipt() -> None:
    receipt = str(paths().tag_receipt(1))

    class Flaky(RunStore):
        lost_replies, failed_reads = 1, 1

        async def create(
            self, path: ObjectPath, data: bytes, *, content_type: str
        ) -> StoredObject | None:
            stored = await super().create(path, data, content_type=content_type)
            if str(path) == receipt and self.lost_replies:
                self.lost_replies = 0
                raise StoreUnavailable("the reply was lost")
            return stored

        async def stat(self, path: ObjectPath) -> StoredObject | None:
            if str(path) == receipt and not self.lost_replies and self.failed_reads:
                self.failed_reads = 0
                raise StoreUnavailable("HTTP 503")
            return await super().stat(path)

    store, jobs = Flaky(), Jobs()
    await write_input_run(store, 10, (1,))
    upload_bundles(store, TAG_RUN, BUNDLES)
    await submission(store, jobs).tag(tag("1"))
    result = await worker(store, delays=(0, 0)).tag_shard(
        TagShard(bucket=BUCKET, run=TAG_RUN, shard=1)
    )
    assert (result.rows, result.skipped, store.failed_reads) == (4, False, 0)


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
    assert summary["corpus_release"] == "ok-corpus-2026-12-08"
    assert summary["classifiers"][TITLE_ID]["papers"] == 4
    assert summary["classifiers"][TA_ID]["papers"] == 4
    # What a pilot has to record before the full run: the largest task's memory and time.
    receipts = [
        TagReceipt.model_validate_json(store.data(paths().tag_receipt(shard))) for shard in (1, 2)
    ]
    memory = [receipt.metrics.host_memory_max_mib or 0 for receipt in receipts]
    assert min(memory) > 10 and summary["host_memory_max_mib"] == max(memory)
    assert summary["wall_seconds_max"] == max(r.metrics.wall_seconds for r in receipts)
    assert summary["gpu_memory_max_mib"] is None
    assert "- host_memory_max_mib: " in store.data(report.markdown_path).decode()


def test_gpu_readings_of_two_classifiers_merge() -> None:
    def stats(samples: int, mean: float, memory: float) -> GpuStats:
        return GpuStats(
            name="L4",
            driver="1",
            samples=samples,
            utilisation_mean=mean,
            utilisation_p50=mean,
            utilisation_p95=mean,
            memory_max_mib=memory,
            power_mean_watts=60,
        )

    merged = merge_gpu([stats(3, 90, 1000), stats(1, 50, 2000)])
    assert merged is not None
    assert (merged.samples, merged.utilisation_mean, merged.memory_max_mib) == (4, 80.0, 2000)
    assert merge_gpu([]) is None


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
    created = datetime(2026, 12, 24, 12, tzinfo=UTC)
    probs = np.full((2, 9, 3), 1 / 3, dtype=np.float32)
    decided = np.zeros((2, 9), dtype=np.int8)
    decided[:, 6] = 2
    decided[1, NR] = 2  # non_research beside empirical
    out = tmp_path / "tags.parquet"

    def written(change: Callable[[pa.Table], pa.Table] = lambda table: table) -> list[str]:
        table = tag_table(
            config, pairs, [3, 2], probs, decided, decided.copy(), created_at=created, input_sha="x"
        )
        write_tags(change(table), out)
        check, problems = check_tags(out, config, 0, WIDTH, pairs.counts(), created)
        assert problems or check.classifiers[TITLE_ID].rows == 1
        return problems

    def replaced(name: str, values: list[object]) -> Callable[[pa.Table], pa.Table]:
        def change(table: pa.Table) -> pa.Table:
            index = table.schema.get_field_index(name)
            field = table.schema.field(index)
            return table.set_column(index, field, pa.array(values, field.type))

        return change

    assert any("non_research beside" in problem for problem in written())
    decided[1, NR] = 1  # a minor non_research beside empirical's main
    assert any("non_research beside" in problem for problem in written())
    decided[1, NR] = 0
    assert written() == []
    nan = replaced("confidence", [float("nan"), float("nan")])
    assert any("confidence is not finite" in problem for problem in written(nan))
    for tokens in ([600, 2], [3, 0]):  # above the limit; none, though every paper has a title
        assert any("n_tokens" in problem for problem in written(replaced("n_tokens", [*tokens])))
    truncated = replaced("truncated", [True, False])
    assert any("truncated" in problem for problem in written(truncated))

    def without(name: str) -> Callable[[pa.Table], pa.Table]:
        return lambda table: table.drop_columns([name])

    def text_ids(table: pa.Table) -> pa.Table:
        return table.set_column(0, "corpusid", pa.array(["7", "8"], pa.string()))  # pyright: ignore[reportUnknownMemberType]

    for broken in (without("n_tokens"), without("truncated"), text_ids):
        assert any("columns or types" in problem for problem in written(broken))
    probs[0, 0] = [0.5, 0.5, 0.5]
    assert any("sum to 1" in problem for problem in written())


def test_a_file_from_another_input_fails_the_origin_check(tmp_path: Path) -> None:
    config = TAG_RUNS[TAG_RUN]
    source = tmp_path / "input.parquet"
    rows = [
        {"corpusid": 7, "title": "A", "abstract": "B", "abstract_source": "s2"},
        {"corpusid": 8, "title": "C", "abstract": None, "abstract_source": None},
    ]
    pq.write_table(pa.Table.from_pylist(rows), source)  # pyright: ignore[reportUnknownMemberType]
    pairs = read_pairs(source, 0, WIDTH)
    created = datetime(2026, 12, 24, 12, tzinfo=UTC)
    probs = np.full((2, 9, 3), 1 / 3, dtype=np.float32)
    decided = np.zeros((2, 9), dtype=np.int8)
    decided[:, 6] = 2
    out = tmp_path / "tags.parquet"
    table = tag_table(
        config, pairs, [3, 2], probs, decided, decided, created_at=created, input_sha="x"
    )
    write_tags(table, out)
    assert check_origin(out, config, pairs, "x") == []
    assert any("input_sha" in problem for problem in check_origin(out, config, pairs, "y"))
    # The same counts by text source, but one paper's corpus ID shifted within the shard.
    rows[0]["corpusid"] = 6
    pq.write_table(pa.Table.from_pylist(rows), source)  # pyright: ignore[reportUnknownMemberType]
    shifted = read_pairs(source, 0, WIDTH)
    assert shifted.counts() == pairs.counts()
    assert any("row by row" in problem for problem in check_origin(out, config, shifted, "x"))
    other = config.model_copy(update={"unsure_below": 0.8})
    found = check_origin(out, other, pairs, "x")
    assert any("config_sha256" in problem for problem in found)
