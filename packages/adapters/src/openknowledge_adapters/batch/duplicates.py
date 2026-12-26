"""Duplicate detection on Cloud Batch: one high-memory Spot task, retried on preemption."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from typing import Annotated, Any, Literal

import aiohttp
from gcloud.aio.auth import Token
from pydantic import BaseModel, ConfigDict, Field, PositiveFloat, PositiveInt

from openknowledge_adapters.batch.config import BatchConfig
from openknowledge_adapters.batch.jobs import ENDED, CloudBatchJobs
from openknowledge_core.duplicates.models import DETECT_FAMILY, DetectJob, DetectMachineType
from openknowledge_core.ingestion.errors import BatchRejected

# Batch's exit code for a task whose Spot VM was preempted.
PREEMPTED = 50001
FULL_MACHINE: DetectMachineType = "n2-highmem-48"


class DetectBatchConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    project: str
    region: str
    service_account: str
    network: str
    subnetwork: str
    image_repository: str
    """The pipelines image's repository; each job names its digest."""
    machine_type: DetectMachineType | None = None
    """Override the machine selected by detection mode."""
    provisioning_model: Literal["SPOT", "STANDARD"] = "SPOT"
    max_run_seconds: PositiveInt = 12 * 60 * 60
    max_retries: Annotated[int, Field(ge=0, le=10)] = 3
    """Retries after a preemption only; any other failure ends the task."""
    boot_disk_gb: PositiveInt = 100
    scratch_disk_gb: PositiveInt = 500
    """Attached pd-balanced scratch disk for staged Parquet inputs, DuckDB spill, and outputs."""
    scratch_mount_path: str = "/mnt/disks/scratch"
    poll_seconds: PositiveFloat = 60.0
    wait_timeout_seconds: PositiveFloat = 24 * 60 * 60


def detect_job_id(job: DetectJob) -> str:
    """At most 63 lowercase characters, stable for retries of the same submission."""
    tag = job.effective_output_tag
    suffix = f"-{tag}" if tag else ""
    prefix = f"dup-{job.export_id}{suffix}"[:30].rstrip("-")
    return f"{prefix}-{job.operation_id.hex}"


def detect_spec(config: DetectBatchConfig, job: DetectJob) -> dict[str, Any]:
    effective_tag = job.effective_output_tag
    labels: dict[str, str] = {
        "source": DETECT_FAMILY,
        "archive-family": DETECT_FAMILY,
        "okp-export-id": job.export_id,
        "okp-mode": job.mode,
        "operation-id": job.operation_id.hex,
    }
    if effective_tag is not None:
        labels["okp-output-tag"] = effective_tag

    commands = [
        "okp",
        "duplicates",
        "detect-batch",
        "--export-id",
        job.export_id,
        "--bucket",
        job.bucket,
        "--rule-version",
        job.rule_version,
        "--sample-seed",
        str(job.sample_seed),
        "--work-dir",
        config.scratch_mount_path,
    ]
    if job.manifest_sha256 is not None:
        commands += ["--manifest-sha256", job.manifest_sha256.lower()]
    if job.max_papers_parts is not None:
        commands += ["--max-papers-parts", str(job.max_papers_parts)]
    if job.sample_only:
        commands += ["--sample-only"]
    if effective_tag is not None:
        commands += ["--output-tag", effective_tag]
    if job.memory_limit is not None:
        commands += ["--memory-limit", job.memory_limit]
    if job.python_memory_budget is not None:
        commands += ["--python-memory-budget", job.python_memory_budget]
    if job.threads is not None:
        commands += ["--threads", str(job.threads)]
    if job.stage_workers is not None:
        commands += ["--stage-workers", str(job.stage_workers)]

    container: dict[str, Any] = {
        "imageUri": f"{config.image_repository}@{job.image_digest}",
        "entrypoint": "/usr/bin/env",
        "commands": commands,
        "volumes": [f"{config.scratch_mount_path}:{config.scratch_mount_path}:rw"],
    }

    default_machine: DetectMachineType = FULL_MACHINE if job.mode == "full" else "n2-highmem-16"
    policy: dict[str, Any] = {
        "machineType": config.machine_type or default_machine,
        "provisioningModel": config.provisioning_model,
        "bootDisk": {"type": "pd-balanced", "sizeGb": str(config.boot_disk_gb)},
        "disks": [
            {
                "newDisk": {"type": "pd-balanced", "sizeGb": str(config.scratch_disk_gb)},
                "deviceName": "scratch",
            }
        ],
    }

    vm_labels: dict[str, str] = {"okp-export-id": job.export_id, "okp-mode": job.mode}
    if effective_tag is not None:
        vm_labels["okp-output-tag"] = effective_tag

    return {
        "taskGroups": [
            {
                "taskCount": "1",
                "parallelism": "1",
                "taskSpec": {
                    "runnables": [{"container": container}],
                    "volumes": [
                        {
                            "deviceName": "scratch",
                            "mountPath": config.scratch_mount_path,
                        }
                    ],
                    "environment": {
                        "variables": {
                            "OKP_IMAGE_DIGEST": job.image_digest,
                            "OKP_BATCH_OPERATION_ID": job.operation_id.hex,
                        }
                    },
                    "maxRunDuration": f"{config.max_run_seconds}s",
                    "maxRetryCount": config.max_retries,
                    "lifecyclePolicies": [
                        {"action": "RETRY_TASK", "actionCondition": {"exitCodes": [PREEMPTED]}}
                    ],
                },
            }
        ],
        "allocationPolicy": {
            "serviceAccount": {"email": config.service_account},
            "instances": [{"policy": policy}],
            "network": {
                "networkInterfaces": [
                    {
                        "network": config.network,
                        "subnetwork": config.subnetwork,
                        "noExternalIpAddress": True,
                    }
                ]
            },
            "labels": vm_labels,
        },
        "labels": labels,
        "logsPolicy": {"destination": "CLOUD_LOGGING"},
    }


class CloudDetectJobs(CloudBatchJobs):
    """Duplicate detection jobs through the Batch client, with their own highmem Spot spec."""

    def __init__(
        self,
        session: aiohttp.ClientSession,
        token: Token,
        config: DetectBatchConfig,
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
            machine_type=config.machine_type or FULL_MACHINE,
            parallelism=1,
            provisioning_model=config.provisioning_model,
            max_run_seconds=config.max_run_seconds,
            poll_seconds=config.poll_seconds,
            wait_timeout_seconds=config.wait_timeout_seconds,
            environment={},
            secrets={},
        )
        super().__init__(session, token, base, api_root=api_root, sleep=sleep)
        self.detect_config = config

    async def submit_detect(self, job: DetectJob) -> str:
        return await self._submit(
            detect_job_id(job), job.operation_id, detect_spec(self.detect_config, job)
        )

    async def active_detect_jobs(self, export_id: str) -> list[str]:
        """Active duplicate-detection jobs for ``export_id``, confirmed against the full list."""
        try:
            found = await self._active(export_id, {"filter": f'labels.source="{DETECT_FAMILY}"'})
        except BatchRejected:
            found = []
        return found or await self._active(export_id, {})

    async def _active(self, export_id: str, query: dict[str, str]) -> list[str]:
        found: list[str] = []
        params = dict(query)
        while True:
            body = await self._call("GET", f"{self._parent}/jobs", params=params)
            for job in body.get("jobs", []):
                labels = job.get("labels", {})
                state = job.get("status", {}).get("state")
                if labels.get("okp-export-id") == export_id and state not in ENDED:
                    found.append(str(job["name"]))
            if not body.get("nextPageToken"):
                return found
            params = {**query, "pageToken": body["nextPageToken"]}
