"""Sharded vector indexing on Cloud Batch: runs the linux/amd64 pipelines image over private VPC."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from typing import Annotated, Any, Literal

import aiohttp
from gcloud.aio.auth import Token
from pydantic import BaseModel, ConfigDict, Field, PositiveFloat, PositiveInt

from openknowledge_adapters.batch.config import BatchConfig
from openknowledge_adapters.batch.jobs import ENDED, CloudBatchJobs
from openknowledge_core.embedding_runs import JobSummary, compact
from openknowledge_core.ingestion.errors import BatchRejected
from openknowledge_core.vectors.commands import VectorLoadJob
from openknowledge_core.vectors.models import CollectionName

VECTOR_BATCH_SOURCE = "vectors"
PREEMPTED = 50001


class VectorBatchConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    project: str
    region: str
    zone: str
    service_account: str
    network: str
    subnetwork: str
    image_repository: str
    """The linux/amd64 pipelines image repository; each job names its digest."""
    qdrant_api_key_secret: str | None = None
    """Optional Secret Manager version injected as QDRANT_API_KEY in each worker."""
    qdrant_ca_cert_secret: str | None = None
    machine_type: str = "e2-standard-4"
    provisioning_model: Literal["SPOT", "STANDARD"] = "SPOT"
    parallelism: PositiveInt = 4
    max_run_seconds: PositiveInt = 3600
    max_retries: Annotated[int, Field(ge=0, le=10)] = 2
    boot_disk_gb: PositiveInt = 32
    poll_seconds: PositiveFloat = 60.0


def vector_job_id(job: VectorLoadJob) -> str:
    """At most 63 lowercase characters, stable for retries of the same submission."""
    prefix = f"vec-{job.generation_id}"[:30].rstrip("-")
    return f"{prefix}-{job.operation_id.hex}"


def vector_spec(config: VectorBatchConfig, job: VectorLoadJob) -> dict[str, Any]:
    commands = [
        "okp",
        "vector",
        "load-shard",
        "--collection",
        job.collection,
        "--generation-id",
        job.generation_id,
        "--run",
        job.embedding_run,
        "--bucket",
        job.curated_bucket,
        "--artifacts-prefix",
        job.artifacts_prefix,
    ]
    variables: dict[str, str] = {
        "OKP_SHARDS": compact(job.shards),
        "OKP_IMAGE_DIGEST": job.image_digest,
        "OKP_BATCH_OPERATION_ID": job.operation_id.hex,
        "OKP_QDRANT_URL": job.qdrant_url,
    }
    environment: dict[str, Any] = {"variables": variables}
    secrets: dict[str, str] = {}
    if config.qdrant_api_key_secret:
        secrets["QDRANT_API_KEY"] = config.qdrant_api_key_secret
    if config.qdrant_ca_cert_secret:
        secrets["OKP_QDRANT_CA_CERT"] = config.qdrant_ca_cert_secret
    if secrets:
        environment["secretVariables"] = secrets
    labels = {
        "source": VECTOR_BATCH_SOURCE,
        "okp-run": job.embedding_run,
        "okp-generation": job.generation_id,
        "operation-id": job.operation_id.hex,
    }
    return {
        "taskGroups": [
            {
                "taskCount": str(len(job.shards)),
                "parallelism": str(min(config.parallelism, len(job.shards))),
                "taskSpec": {
                    "runnables": [
                        {
                            "container": {
                                "imageUri": f"{config.image_repository}@{job.image_digest}",
                                "entrypoint": "/usr/bin/env",
                                "commands": commands,
                            }
                        }
                    ],
                    "environment": environment,
                    "maxRunDuration": f"{config.max_run_seconds}s",
                    "maxRetryCount": config.max_retries,
                    "lifecyclePolicies": [
                        {"action": "RETRY_TASK", "actionCondition": {"exitCodes": [PREEMPTED]}}
                    ],
                },
            }
        ],
        "allocationPolicy": {
            "location": {"allowedLocations": [f"zones/{config.zone}"]},
            "serviceAccount": {"email": config.service_account},
            "instances": [
                {
                    "policy": {
                        "machineType": config.machine_type,
                        "provisioningModel": config.provisioning_model,
                        "bootDisk": {"type": "pd-balanced", "sizeGb": str(config.boot_disk_gb)},
                    }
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
            "labels": {"okp-run": job.embedding_run, "okp-generation": job.generation_id},
        },
        "labels": labels,
        "logsPolicy": {"destination": "CLOUD_LOGGING"},
    }


class CloudVectorJobs(CloudBatchJobs):
    """Cloud Batch job client for sharded vector loading."""

    def __init__(
        self,
        session: aiohttp.ClientSession,
        token: Token,
        config: VectorBatchConfig,
        *,
        api_root: str,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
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
        self.vector_config = config

    async def submit_vector_load(self, job: VectorLoadJob) -> str:
        return await self._submit(
            vector_job_id(job), job.operation_id, vector_spec(self.vector_config, job)
        )

    async def active_vector_jobs(self, collection: CollectionName) -> list[str]:
        """Active vector-loading jobs targeting ``collection`` (or its generation prefix)."""
        try:
            found = await self._active(
                collection, {"filter": f'labels.source="{VECTOR_BATCH_SOURCE}"'}
            )
        except BatchRejected:
            found = []
        return found or await self._active(collection, {})

    async def _active(self, collection: CollectionName, query: dict[str, str]) -> list[str]:
        found: list[str] = []
        params = dict(query)
        while True:
            body = await self._call("GET", f"{self._parent}/jobs", params=params)
            for job in body.get("jobs", []):
                labels = job.get("labels", {})
                state = job.get("status", {}).get("state")
                if labels.get("source") != VECTOR_BATCH_SOURCE or state in ENDED:
                    continue
                gen = labels.get("okp-generation", "")
                if not gen or gen in collection:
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
