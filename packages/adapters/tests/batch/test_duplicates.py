"""Tests for Cloud Batch duplicate-detection specs, job IDs, and active-job lookup."""

from __future__ import annotations

from typing import Any, cast
from uuid import UUID

import aiohttp
import pytest
from gcloud.aio.auth import Token
from pydantic import ValidationError

from openknowledge_adapters.batch.duplicates import (
    CloudDetectJobs,
    DetectBatchConfig,
    detect_job_id,
    detect_spec,
)
from openknowledge_core.duplicates.models import DETECT_FAMILY, DetectJob

CONFIG = DetectBatchConfig(
    project="p",
    region="europe-west4",
    service_account="openknowledge-dup@p.iam.gserviceaccount.com",
    network="projects/p/global/networks/n",
    subnetwork="projects/p/regions/europe-west4/subnetworks/s",
    image_repository="europe-west4-docker.pkg.dev/p/r/pipelines",
)
JOB = DetectJob(
    bucket="curated",
    export_id="20261207",
    image_digest="sha256:" + "a" * 64,
    operation_id=UUID(int=42),
)


def test_full_spot_highmem_spec_with_scratch_disk_and_preemption_retry() -> None:
    spec = detect_spec(CONFIG, JOB)
    group = spec["taskGroups"][0]
    task = group["taskSpec"]
    assert (group["taskCount"], group["parallelism"]) == ("1", "1")
    assert task["maxRunDuration"] == "43200s"
    assert task["maxRetryCount"] == 3
    assert task["lifecyclePolicies"] == [
        {"action": "RETRY_TASK", "actionCondition": {"exitCodes": [50001]}}
    ]
    assert task["environment"]["variables"] == {
        "OKP_IMAGE_DIGEST": JOB.image_digest,
        "OKP_BATCH_OPERATION_ID": JOB.operation_id.hex,
    }
    container = task["runnables"][0]["container"]
    assert container["imageUri"] == f"{CONFIG.image_repository}@{JOB.image_digest}"
    assert container["entrypoint"] == "/usr/bin/env"
    assert container["commands"][:3] == ["okp", "duplicates", "detect-batch"]
    assert "--export-id" in container["commands"] and "20261207" in container["commands"]
    assert "--bucket" in container["commands"] and "curated" in container["commands"]
    assert "--work-dir" in container["commands"] and "/mnt/disks/scratch" in container["commands"]
    assert container["volumes"] == ["/mnt/disks/scratch:/mnt/disks/scratch:rw"]
    assert task["volumes"] == [{"deviceName": "scratch", "mountPath": "/mnt/disks/scratch"}]

    instance = spec["allocationPolicy"]["instances"][0]["policy"]
    assert instance["machineType"] == "n2-highmem-16"
    assert instance["provisioningModel"] == "SPOT"
    assert instance["bootDisk"] == {"type": "pd-balanced", "sizeGb": "100"}
    assert instance["disks"] == [
        {"newDisk": {"type": "pd-balanced", "sizeGb": "500"}, "deviceName": "scratch"}
    ]
    nic = spec["allocationPolicy"]["network"]["networkInterfaces"][0]
    assert nic["noExternalIpAddress"] is True
    assert spec["labels"]["source"] == DETECT_FAMILY
    assert spec["labels"]["okp-export-id"] == "20261207"
    assert spec["labels"]["okp-mode"] == "full"
    assert spec["allocationPolicy"]["labels"] == {"okp-export-id": "20261207", "okp-mode": "full"}


def test_subset_mode_spec_passes_flags_and_labels() -> None:
    subset_job = DetectJob(
        bucket="curated",
        export_id="20261207",
        image_digest="sha256:" + "b" * 64,
        max_papers_parts=2,
        output_tag="subset-2p",
        memory_limit="96GB",
        python_memory_budget="16GB",
        threads=16,
        manifest_sha256="c" * 64,
        operation_id=UUID(int=99),
    )
    spec = detect_spec(CONFIG, subset_job)
    cmds = spec["taskGroups"][0]["taskSpec"]["runnables"][0]["container"]["commands"]
    assert ["--max-papers-parts", "2"] == cmds[
        cmds.index("--max-papers-parts") : cmds.index("--max-papers-parts") + 2
    ]
    assert ["--output-tag", "subset-2p"] == cmds[
        cmds.index("--output-tag") : cmds.index("--output-tag") + 2
    ]
    assert ["--memory-limit", "96GB"] == cmds[
        cmds.index("--memory-limit") : cmds.index("--memory-limit") + 2
    ]
    assert ["--python-memory-budget", "16GB"] == cmds[
        cmds.index("--python-memory-budget") : cmds.index("--python-memory-budget") + 2
    ]
    assert ["--threads", "16"] == cmds[cmds.index("--threads") : cmds.index("--threads") + 2]
    assert ["--manifest-sha256", "c" * 64] == cmds[
        cmds.index("--manifest-sha256") : cmds.index("--manifest-sha256") + 2
    ]
    assert spec["labels"]["okp-mode"] == "subset"
    assert spec["labels"]["okp-output-tag"] == "subset-2p"


def test_non_full_jobs_without_explicit_tag_get_isolated_output_tag() -> None:
    sub = DetectJob(
        bucket="curated",
        export_id="20261207",
        image_digest="sha256:" + "b" * 64,
        max_papers_parts=3,
        operation_id=UUID(int=101),
    )
    spec_sub = detect_spec(CONFIG, sub)
    cmds_sub = spec_sub["taskGroups"][0]["taskSpec"]["runnables"][0]["container"]["commands"]
    assert ["--output-tag", "subset-3"] == cmds_sub[
        cmds_sub.index("--output-tag") : cmds_sub.index("--output-tag") + 2
    ]
    assert spec_sub["labels"]["okp-output-tag"] == "subset-3"
    assert detect_job_id(sub).startswith("dup-20261207-subset-3-")

    sample = DetectJob(
        bucket="curated",
        export_id="20261207",
        image_digest="sha256:" + "b" * 64,
        sample_only=True,
        operation_id=UUID(int=102),
    )
    spec_sample = detect_spec(CONFIG, sample)
    assert spec_sample["labels"]["okp-output-tag"] == "sample-only"
    assert detect_job_id(sample).startswith("dup-20261207-sample-only-")


def test_detect_job_id_is_short_lowercase_and_stable() -> None:
    tagged = JOB.model_copy(update={"output_tag": "a-very-long-subset-smoke-test-tag-name"})
    for j in (JOB, tagged):
        name = detect_job_id(j)
        assert name == detect_job_id(j)
        assert len(name) <= 63
        assert name == name.lower()
        assert name.startswith("dup-20261207-")


class _ListedDetectJobs(CloudDetectJobs):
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


def _job_entry(name: str, export_id: str, state: str) -> dict[str, Any]:
    return {"name": name, "labels": {"okp-export-id": export_id}, "status": {"state": state}}


async def test_active_detect_jobs_falls_back_to_full_list_when_filtered_empty() -> None:
    running = _job_entry("jobs/a", "20261207", "RUNNING")
    listed = _ListedDetectJobs([running, _job_entry("jobs/b", "20261207", "SUCCEEDED")], [])
    assert await listed.active_detect_jobs("20261207") == ["jobs/a"]
    assert listed.queries == [{"filter": f'labels.source="{DETECT_FAMILY}"'}, {}]


async def test_active_detect_jobs_filters_by_export_id() -> None:
    other = _job_entry("jobs/c", "20261208", "RUNNING")
    mine = _job_entry("jobs/d", "20261207", "QUEUED")
    listed = _ListedDetectJobs([other, mine], [other, mine])
    assert await listed.active_detect_jobs("20261207") == ["jobs/d"]
    assert len(listed.queries) == 1


@pytest.mark.parametrize("bad_machine", ["n2-highmem-128", "g2-standard-4", "c3-highmem-176"])
def test_detect_batch_config_rejects_unapproved_machine_type(bad_machine: str) -> None:
    with pytest.raises(ValidationError):
        DetectBatchConfig.model_validate({**CONFIG.model_dump(), "machine_type": bad_machine})
