"""Embedding and tag runs on Cloud Batch: one GPU task per shard, retried after preemption only."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from typing import Annotated, Any, Literal

import aiohttp
from gcloud.aio.auth import Token
from pydantic import BaseModel, ConfigDict, Field, PositiveFloat, PositiveInt

from openknowledge_adapters.batch.config import BatchConfig
from openknowledge_adapters.batch.jobs import ENDED, CloudBatchJobs
from openknowledge_core.embedding_runs import FAMILY, EmbedJob, JobSummary, TagJob, compact
from openknowledge_core.ingestion.errors import BatchRejected

# Batch's exit code for a task whose Spot VM was preempted.
PREEMPTED = 50001


class EmbedBatchConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    project: str
    region: str
    service_account: str
    network: str
    subnetwork: str
    image_repository: str
    """The GPU image's repository; each job names its digest."""
    machine_type: str = "g2-standard-4"
    provisioning_model: Literal["SPOT", "STANDARD"] = "SPOT"
    parallelism: PositiveInt = 1
    max_run_seconds: PositiveInt = 2700
    max_retries: Annotated[int, Field(ge=0, le=10)] = 2
    """Retries after a preemption only; any other failure ends the task."""
    tasks_per_vm: Literal[1] = 1
    """Each task gets a VM and its one GPU to itself. Without it, Batch packs tasks by its default
    computeResource (2 vCPU, 2 GiB), and the Granite run had two tasks sharing each L4."""
    task_cpu_milli: PositiveInt = 3000
    task_memory_mib: PositiveInt = 10240
    """What one task asks for: more than half of a g2-standard-4 (4 vCPU, 16 GB), so a second
    task never fits beside it even without ``taskCountPerNode``, and within what the VM leaves
    to tasks."""
    boot_disk_gb: PositiveInt = 64
    container_options: str = ""
    """Extra ``docker run`` options, should a GPU need one."""
    poll_seconds: PositiveFloat = 60.0


def embed_job_id(job: EmbedJob) -> str:
    """At most 63 lowercase characters, stable for retries of the same submission."""
    return f"emb-{job.run}"[:30].rstrip("-") + f"-{job.operation_id.hex}"


def tag_job_id(job: TagJob) -> str:
    """At most 63 lowercase characters, stable for retries of the same submission."""
    return f"tag-{job.run}"[:30].rstrip("-") + f"-{job.operation_id.hex}"


def embed_spec(config: EmbedBatchConfig, job: EmbedJob) -> dict[str, Any]:
    return _gpu_spec(config, job, "embed-shard")


def tag_spec(config: EmbedBatchConfig, job: TagJob) -> dict[str, Any]:
    """The same GPU task as embedding, running ``okp embeddings tag-shard``."""
    return _gpu_spec(config, job, "tag-shard")


def _gpu_spec(config: EmbedBatchConfig, job: EmbedJob | TagJob, step: str) -> dict[str, Any]:
    labels = {
        "source": FAMILY,
        "archive-family": FAMILY,
        "okp-run": job.run,
        "okp-phase": job.phase,
        "operation-id": job.operation_id.hex,
    }
    container: dict[str, Any] = {
        "imageUri": f"{config.image_repository}@{job.image_digest}",
        # On its GPU boot image Batch starts the container through `sh -c '... "$@"' --` with the
        # commands as arguments, so the image's ENTRYPOINT okp never runs (the first pilot task
        # failed with "embeddings: not found"). The commands name okp themselves, and env runs
        # them the same way whether Batch keeps this entrypoint, the image's, or its wrapper.
        "entrypoint": "/usr/bin/env",
        "commands": ["okp", "embeddings", step, "--run", job.run, "--bucket", job.bucket],
    }
    if config.container_options:
        container["options"] = config.container_options
    return {
        "taskGroups": [
            {
                # Each task reads its shard from OKP_SHARDS by BATCH_TASK_INDEX, since a job takes
                # at most 200 taskEnvironments and a run has thousands of shards.
                "taskCount": str(len(job.shards)),
                "parallelism": str(min(config.parallelism, len(job.shards))),
                "taskCountPerNode": str(config.tasks_per_vm),
                "taskSpec": {
                    "computeResource": {
                        "cpuMilli": str(config.task_cpu_milli),
                        "memoryMib": str(config.task_memory_mib),
                    },
                    "runnables": [{"container": container}],
                    "environment": {
                        "variables": {
                            "OKP_SHARDS": compact(job.shards),
                            "OKP_IMAGE_DIGEST": job.image_digest,
                            "OKP_BATCH_OPERATION_ID": job.operation_id.hex,
                        }
                    },
                    "maxRunDuration": f"{config.max_run_seconds}s",
                    "maxRetryCount": config.max_retries,
                    # With a RETRY_TASK policy, exit codes it does not list are not retried.
                    "lifecyclePolicies": [
                        {"action": "RETRY_TASK", "actionCondition": {"exitCodes": [PREEMPTED]}}
                    ],
                },
            }
        ],
        "allocationPolicy": {
            "serviceAccount": {"email": config.service_account},
            "instances": [
                {
                    "installGpuDrivers": True,
                    "policy": {
                        "machineType": config.machine_type,
                        "provisioningModel": config.provisioning_model,
                        "bootDisk": {"type": "pd-balanced", "sizeGb": str(config.boot_disk_gb)},
                    },
                }
            ],
            "network": {
                "networkInterfaces": [
                    {
                        "network": config.network,
                        "subnetwork": config.subnetwork,
                        "noExternalIpAddress": True,
                    }
                ]
            },
            # Batch puts these on the VMs it creates, so billing can be filtered by run.
            "labels": {"okp-run": job.run, "okp-phase": job.phase},
        },
        "labels": labels,
        "logsPolicy": {"destination": "CLOUD_LOGGING"},
    }


class CloudEmbedJobs(CloudBatchJobs):
    """Embedding and tag jobs through the same Batch client as downloads, with their own spec."""

    def __init__(
        self,
        session: aiohttp.ClientSession,
        token: Token,
        config: EmbedBatchConfig,
        *,
        api_root: str,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        # The base class needs a download config only for its own specs, which this never sends.
        base = BatchConfig(
            project=config.project,
            region=config.region,
            service_account=config.service_account,
            network=config.network,
            subnetwork=config.subnetwork,
            image=config.image_repository,
            machine_type=config.machine_type,
            parallelism=config.parallelism,
            provisioning_model=config.provisioning_model,
            max_run_seconds=config.max_run_seconds,
            poll_seconds=config.poll_seconds,
            environment={},
            secrets={},
        )
        super().__init__(session, token, base, api_root=api_root, sleep=sleep)
        self.embed_config = config

    async def submit_embed(self, job: EmbedJob) -> str:
        return await self._submit(
            embed_job_id(job), job.operation_id, embed_spec(self.embed_config, job)
        )

    async def submit_tag(self, job: TagJob) -> str:
        return await self._submit(
            tag_job_id(job), job.operation_id, tag_spec(self.embed_config, job)
        )

    async def active_tag_jobs(self, run: str) -> list[str]:
        """A tag run's jobs that have not ended, found by its okp-run label as embedding's are."""
        return await self.active_embed_jobs(run)

    async def active_embed_jobs(self, run: str) -> list[str]:
        """This run's jobs that have not ended; the run's label is always checked here.

        Batch is asked for embedding jobs by a label key without a hyphen. A filter it refuses,
        or one that finds nothing, is confirmed by listing every job, so the guard against a
        second job never rests on an empty filtered answer.
        """
        try:
            found = await self._active(run, {"filter": f'labels.source="{FAMILY}"'})
        except BatchRejected:
            found = []
        return found or await self._active(run, {})

    async def _active(self, run: str, query: dict[str, str]) -> list[str]:
        found: list[str] = []
        params = dict(query)
        while True:
            body = await self._call("GET", f"{self._parent}/jobs", params=params)
            for job in body.get("jobs", []):
                labels = job.get("labels", {})
                state = job.get("status", {}).get("state")
                if labels.get("okp-run") == run and state not in ENDED:
                    found.append(str(job["name"]))
            if not body.get("nextPageToken"):
                return found
            params = {**query, "pageToken": body["nextPageToken"]}

    async def describe(self, name: str) -> JobSummary:
        body = await self._call("GET", name)
        status = body.get("status", {})
        tasks: dict[str, int] = {}
        for group in status.get("taskGroups", {}).values():
            for state, count in group.get("counts", {}).items():
                tasks[state] = tasks.get(state, 0) + int(count)
        duration = status.get("runDuration")
        return JobSummary(
            name=name,
            state=str(status.get("state", "UNKNOWN")),
            tasks=tasks,
            run_seconds=float(duration.rstrip("s")) if isinstance(duration, str) else None,
            labels=body.get("labels", {}),
        )
