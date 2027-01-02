from typing import Any, cast
from uuid import UUID

import aiohttp
from gcloud.aio.auth import Token

from openknowledge_adapters.batch.embed import (
    CloudEmbedJobs,
    EmbedBatchConfig,
    embed_job_id,
    embed_spec,
    tag_job_id,
    tag_spec,
)
from openknowledge_core.embedding_runs import EmbedJob, TagJob, expand

CONFIG = EmbedBatchConfig(
    project="p",
    region="europe-west4",
    service_account="openknowledge-embed@p.iam.gserviceaccount.com",
    network="projects/p/global/networks/n",
    subnetwork="projects/p/regions/europe-west4/subnetworks/s",
    image_repository="europe-west4-docker.pkg.dev/p/r/pipelines-gpu",
)
JOB = EmbedJob(
    run="granite-r2-v1",
    bucket="curated",
    shards=(15, 255, 256, 257),
    image_digest="sha256:" + "a" * 64,
    phase="pilot",
    operation_id=UUID(int=7),
)


TAG_JOB = TagJob(
    run="archetype-v05-r1",
    bucket="curated",
    shards=(15, 255),
    image_digest="sha256:" + "a" * 64,
    phase="pilot",
    operation_id=UUID(int=8),
)


def test_one_spot_l4_task_per_shard_retried_only_after_preemption() -> None:
    spec = embed_spec(CONFIG, JOB)
    group = spec["taskGroups"][0]
    task = group["taskSpec"]
    assert (group["taskCount"], group["parallelism"]) == ("4", "1")
    assert expand(task["environment"]["variables"]["OKP_SHARDS"]) == JOB.shards
    assert task["environment"]["variables"]["OKP_IMAGE_DIGEST"] == JOB.image_digest
    assert task["maxRunDuration"] == "2700s"
    assert task["maxRetryCount"] == 2
    assert task["lifecyclePolicies"] == [
        {"action": "RETRY_TASK", "actionCondition": {"exitCodes": [50001]}}
    ]
    container = task["runnables"][0]["container"]
    assert container["imageUri"] == f"{CONFIG.image_repository}@{JOB.image_digest}"
    # The commands carry okp themselves, since Batch's GPU wrapper skips the image's entrypoint.
    assert container["entrypoint"] == "/usr/bin/env"
    assert container["commands"][:3] == ["okp", "embeddings", "embed-shard"]
    assert "options" not in container
    instance = spec["allocationPolicy"]["instances"][0]
    assert instance["installGpuDrivers"] is True
    assert instance["policy"]["machineType"] == "g2-standard-4"
    assert instance["policy"]["provisioningModel"] == "SPOT"
    nic = spec["allocationPolicy"]["network"]["networkInterfaces"][0]
    assert nic["noExternalIpAddress"] is True
    assert spec["allocationPolicy"]["labels"] == {"okp-run": "granite-r2-v1", "okp-phase": "pilot"}
    assert spec["labels"]["okp-run"] == "granite-r2-v1"
    assert spec["labels"]["source"] == "embedding-run"


def test_job_id_is_short_lowercase_and_stable() -> None:
    name = embed_job_id(JOB)
    assert name == embed_job_id(JOB)
    assert len(name) <= 63 and name == name.lower()
    assert name.startswith("emb-granite-r2-v1-")


class ListedJobs(CloudEmbedJobs):
    """Batch's job list, with a filter that matches ``filtered`` jobs only."""

    def __init__(self, jobs: list[dict[str, Any]], filtered: list[dict[str, Any]]) -> None:
        super().__init__(
            cast(aiohttp.ClientSession, None), cast(Token, None), CONFIG, api_root="https://x"
        )
        self.jobs = jobs
        self.filtered = filtered
        self.queries: list[dict[str, str]] = []

    async def _call(self, method: str, path: str, **kwargs: Any) -> dict[str, Any]:  # noqa: ANN401
        params = cast(dict[str, str], kwargs.get("params", {}))
        self.queries.append(params)
        return {"jobs": self.filtered if "filter" in params else self.jobs}


def job(name: str, run: str, state: str) -> dict[str, Any]:
    return {"name": name, "labels": {"okp-run": run}, "status": {"state": state}}


async def test_an_empty_filtered_answer_is_confirmed_by_the_full_list() -> None:
    running = job("jobs/a", "granite-r2-v1", "RUNNING")
    listed = ListedJobs([running, job("jobs/b", "granite-r2-v1", "SUCCEEDED")], filtered=[])
    assert await listed.active_embed_jobs("granite-r2-v1") == ["jobs/a"]
    assert listed.queries == [{"filter": 'labels.source="embedding-run"'}, {}]


async def test_a_filtered_answer_still_checks_the_run_label() -> None:
    other = job("jobs/c", "other-run", "RUNNING")
    mine = job("jobs/d", "granite-r2-v1", "QUEUED")
    listed = ListedJobs([other, mine], filtered=[other, mine])
    assert await listed.active_embed_jobs("granite-r2-v1") == ["jobs/d"]
    assert len(listed.queries) == 1


def test_tag_jobs_run_tag_shard_on_the_same_gpu_task() -> None:
    job = TagJob(
        run="archetype-v05-r1",
        bucket="curated",
        shards=(15, 255),
        image_digest="sha256:" + "a" * 64,
        phase="pilot",
        operation_id=UUID(int=8),
    )
    spec = tag_spec(CONFIG, job)
    task = spec["taskGroups"][0]["taskSpec"]
    container = task["runnables"][0]["container"]
    assert container["commands"] == [
        "okp",
        "embeddings",
        "tag-shard",
        "--run",
        "archetype-v05-r1",
        "--bucket",
        "curated",
    ]
    assert expand(task["environment"]["variables"]["OKP_SHARDS"]) == (15, 255)
    assert (
        task["lifecyclePolicies"]
        == embed_spec(CONFIG, JOB)["taskGroups"][0]["taskSpec"]["lifecyclePolicies"]
    )
    assert spec["labels"]["okp-run"] == "archetype-v05-r1"
    assert spec["labels"]["source"] == "embedding-run"
    name = tag_job_id(job)
    assert name.startswith("tag-archetype-v05-r1") and len(name) <= 63


def test_every_gpu_task_has_a_vm_to_itself() -> None:
    for spec in (embed_spec(CONFIG, JOB), tag_spec(CONFIG, TAG_JOB)):
        group = spec["taskGroups"][0]
        assert group["taskCountPerNode"] == "1"
        resources = group["taskSpec"]["computeResource"]
        assert resources == {"cpuMilli": "3000", "memoryMib": "10240"}
        # A g2-standard-4 has 4 vCPU and 16 GB: two such tasks cannot share it.
        assert 2 * int(resources["cpuMilli"]) > 4000 and 2 * int(resources["memoryMib"]) > 16384


class SubmittedJobs(CloudEmbedJobs):
    """Records the JSON body each submission sends to Batch."""

    def __init__(self) -> None:
        super().__init__(
            cast(aiohttp.ClientSession, None), cast(Token, None), CONFIG, api_root="https://x"
        )
        self.bodies: list[dict[str, Any]] = []

    async def _call(self, method: str, path: str, **kwargs: Any) -> dict[str, Any]:  # noqa: ANN401
        if method == "POST":
            self.bodies.append(cast(dict[str, Any], kwargs["json"]))
        return {}


async def test_submitted_jobs_carry_one_task_per_vm() -> None:
    jobs = SubmittedJobs()
    await jobs.submit_embed(JOB)
    await jobs.submit_tag(TAG_JOB)
    assert len(jobs.bodies) == 2
    for body in jobs.bodies:
        group = body["taskGroups"][0]
        assert group["taskCountPerNode"] == "1"
        assert group["taskSpec"]["computeResource"]["cpuMilli"] == "3000"
        assert body["allocationPolicy"]["instances"][0]["policy"]["machineType"] == "g2-standard-4"
