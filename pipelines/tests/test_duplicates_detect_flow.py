"""Tests for the Prefect duplicates-detect Batch flow and deployment entry point."""

from __future__ import annotations

from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from typing import Any
from uuid import UUID

import pytest

from openknowledge_core.duplicates import DetectionRefused, DetectJob, DetectJobs
from openknowledge_core.ingestion import JobOutcome
from openknowledge_core.ingestion.errors import BatchRejected, BatchRequestRejected, BatchTimedOut
from openknowledge_pipelines import admission, bootstrap, deployments
from openknowledge_pipelines.flows.duplicates_detect import duplicates_detect_flow
from openknowledge_pipelines.settings import DetectBatchSettings

DIGEST = "sha256:" + "a" * 64
DETECT_ENV = {
    "OKP_DUPLICATES_BUCKET": "curated",
    "OKP_IMAGE_DIGEST": DIGEST,
    "OKP_BATCH_PROJECT": "proj-1",
    "OKP_BATCH_REGION": "europe-west4",
    "OKP_BATCH_NETWORK": "projects/proj-1/global/networks/net",
    "OKP_DETECT_BATCH_SERVICE_ACCOUNT": "dup@proj-1.iam.gserviceaccount.com",
    "OKP_DETECT_BATCH_SUBNETWORK": "projects/proj-1/regions/europe-west4/subnetworks/sub",
    "OKP_DETECT_BATCH_IMAGE_REPOSITORY": "europe-west4-docker.pkg.dev/proj-1/repo/pipelines",
}


class _FakeDetectJobs:
    def __init__(
        self,
        *,
        active: list[str] | Exception | None = None,
        outcome: JobOutcome | Exception = JobOutcome.SUCCEEDED,
    ) -> None:
        self.active = active or []
        self.outcome = outcome
        self.submit_error: Exception | None = None
        self.submitted: list[DetectJob] = []
        self.waited: list[str] = []
        self.checked_exports: list[str] = []

    async def submit_detect(self, job: DetectJob) -> str:
        self.submitted.append(job)
        if self.submit_error is not None:
            raise self.submit_error
        return f"projects/proj-1/locations/europe-west4/jobs/dup-{job.export_id}"

    async def active_detect_jobs(self, export_id: str) -> list[str]:
        self.checked_exports.append(export_id)
        if isinstance(self.active, Exception):
            raise self.active
        return list(self.active)

    async def wait(self, name: str) -> JobOutcome:
        self.waited.append(name)
        if isinstance(self.outcome, Exception):
            raise self.outcome
        return self.outcome


def _settings(monkeypatch: pytest.MonkeyPatch) -> DetectBatchSettings:
    for key, value in DETECT_ENV.items():
        monkeypatch.setenv(key, value)
    return DetectBatchSettings()  # pyright: ignore[reportCallIssue]


@pytest.mark.usefixtures("prefect_server")
async def test_detect_flow_dry_run_returns_validated_spec_without_submitting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _settings(monkeypatch)
    fake_jobs = _FakeDetectJobs()
    flow = duplicates_detect_flow(
        fake_jobs,
        lambda job: bootstrap.build_detect_spec(
            settings, job, machine_type="n2-highmem-8", spot=False
        ),
        task_retries=0,
        retry_delay_seconds=0.0,
    )
    job = DetectJob(
        bucket="curated",
        export_id="20261207",
        image_digest=DIGEST,
        output_tag="smoke-2p",
        max_papers_parts=2,
        operation_id=UUID(int=12),
    )

    result = await flow(job, True)

    assert result.dry_run is True
    assert result.submitted is False
    assert result.job_name is None
    assert result.outcome is None
    assert result.mode == "subset"
    assert result.max_papers_parts == 2
    assert result.output_tag == "smoke-2p"
    assert result.job_id.startswith("dup-20261207-smoke-2p-")
    policy = result.spec["allocationPolicy"]["instances"][0]["policy"]
    assert policy["machineType"] == "n2-highmem-8"
    assert policy["provisioningModel"] == "STANDARD"
    cmds = result.spec["taskGroups"][0]["taskSpec"]["runnables"][0]["container"]["commands"]
    assert "--max-papers-parts" in cmds and "2" in cmds
    assert fake_jobs.submitted == []
    assert fake_jobs.checked_exports == []


@pytest.mark.usefixtures("prefect_server")
async def test_detect_flow_submits_smoke_test_and_waits_for_completion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _settings(monkeypatch)
    fake_jobs = _FakeDetectJobs(outcome=JobOutcome.SUCCEEDED)
    flow = duplicates_detect_flow(
        fake_jobs,
        lambda job: bootstrap.build_detect_spec(settings, job, spot=True),
        task_retries=0,
        retry_delay_seconds=0.0,
    )
    job = DetectJob(
        bucket="curated",
        export_id="20261207",
        image_digest=DIGEST,
        output_tag="smoke-1p",
        max_papers_parts=1,
        operation_id=UUID(int=34),
    )

    result = await flow(job, False)

    assert result.dry_run is False
    assert result.submitted is True
    assert result.outcome == "succeeded"
    assert result.job_name == "projects/proj-1/locations/europe-west4/jobs/dup-20261207"
    assert fake_jobs.checked_exports == ["20261207"]
    assert fake_jobs.submitted == [job]
    assert fake_jobs.waited == [result.job_name]


@pytest.mark.usefixtures("prefect_server")
async def test_detect_flow_refuses_duplicate_active_job_and_failed_outcome(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _settings(monkeypatch)
    job = DetectJob(
        bucket="curated",
        export_id="20261207",
        image_digest=DIGEST,
        operation_id=UUID(int=56),
    )

    busy = _FakeDetectJobs(active=["projects/proj-1/locations/europe-west4/jobs/existing"])
    flow_busy = duplicates_detect_flow(
        busy,
        lambda j: bootstrap.build_detect_spec(settings, j),
        task_retries=0,
        retry_delay_seconds=0.0,
    )
    with pytest.raises(DetectionRefused, match="Active duplicate-detection job"):
        await flow_busy(job, False)
    assert busy.submitted == []

    failing = _FakeDetectJobs(outcome=JobOutcome.FAILED)
    flow_fail = duplicates_detect_flow(
        failing,
        lambda j: bootstrap.build_detect_spec(settings, j),
        task_retries=0,
        retry_delay_seconds=0.0,
    )
    with pytest.raises(DetectionRefused, match="failed"):
        await flow_fail(job, False)
    assert len(failing.submitted) == 1


@pytest.mark.usefixtures("prefect_server")
async def test_deployment_entrypoint_supports_dry_run_and_overrides(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _settings(monkeypatch)
    opened: list[dict[str, Any]] = []
    fake_jobs = _FakeDetectJobs()

    @asynccontextmanager
    async def fake_open(
        settings: DetectBatchSettings,
        *,
        machine_type: str | None = None,
        spot: bool | None = None,
    ) -> AsyncGenerator[DetectJobs, None]:
        opened.append({"machine_type": machine_type, "spot": spot})
        yield fake_jobs

    @asynccontextmanager
    async def noop_admission(**_kwargs: object) -> AsyncGenerator[None, None]:
        yield

    monkeypatch.setattr(bootstrap, "open_detect_jobs", fake_open)
    monkeypatch.setattr(admission, "execution", noop_admission)

    dry = await deployments.duplicates_detect(
        export_id="20261207",
        output_tag="smoke-2p",
        max_papers_parts=2,
        machine_type="n2-highmem-8",
        spot=False,
        dry_run=True,
    )
    assert dry.dry_run is True
    assert dry.submitted is False
    assert opened == []
    assert dry.spec["allocationPolicy"]["instances"][0]["policy"]["machineType"] == "n2-highmem-8"
    assert dry.spec["allocationPolicy"]["instances"][0]["policy"]["provisioningModel"] == "STANDARD"

    live = await deployments.duplicates_detect(
        export_id="20261207",
        output_tag="smoke-2p",
        max_papers_parts=2,
        machine_type="n2-highmem-16",
        spot=True,
        dry_run=False,
    )
    assert live.dry_run is False
    assert live.submitted is True
    assert opened == [{"machine_type": "n2-highmem-16", "spot": True}]
    assert len(fake_jobs.submitted) == 1
    assert fake_jobs.submitted[0].max_papers_parts == 2
    assert fake_jobs.submitted[0].output_tag == "smoke-2p"


@pytest.mark.usefixtures("prefect_server")
async def test_deployment_and_settings_reject_unapproved_machine_type(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from prefect.exceptions import ParameterTypeError
    from pydantic import ValidationError

    _settings(monkeypatch)
    with pytest.raises((ParameterTypeError, DetectionRefused, ValidationError)):
        await deployments.duplicates_detect(
            export_id="20261207",
            machine_type="n2-highmem-128",  # type: ignore[arg-type]
            dry_run=True,
        )

    # Calling .fn directly also enforces the allowlist at runtime
    with pytest.raises(DetectionRefused, match="Unsupported machine_type"):
        await deployments.duplicates_detect.fn(
            export_id="20261207",
            machine_type="n2-highmem-128",  # type: ignore[arg-type]
            dry_run=True,
        )

    monkeypatch.setenv("OKP_DETECT_BATCH_MACHINE_TYPE", "n2-highmem-128")
    with pytest.raises(ValidationError):
        DetectBatchSettings()  # pyright: ignore[reportCallIssue]


@pytest.mark.usefixtures("prefect_server")
async def test_deployment_retains_admission_unless_the_job_is_known_to_have_ended(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _settings(monkeypatch)
    fake_jobs = _FakeDetectJobs()
    admissions: list[str] = []

    @asynccontextmanager
    async def fake_open(
        settings: DetectBatchSettings, **_kwargs: object
    ) -> AsyncGenerator[DetectJobs]:
        yield fake_jobs

    @asynccontextmanager
    async def fake_admission(**kwargs: object) -> AsyncGenerator[None]:
        assert kwargs == {}
        try:
            yield
        except BaseException:
            admissions.append("retained")
            raise
        admissions.append("released")

    monkeypatch.setattr(bootstrap, "open_detect_jobs", fake_open)
    monkeypatch.setattr(admission, "execution", fake_admission)

    done = await deployments.duplicates_detect(
        export_id="20261207", max_papers_parts=2, dry_run=False
    )
    assert done.output_tag == "subset-2"

    fake_jobs.outcome = JobOutcome.FAILED
    with pytest.raises(DetectionRefused, match="failed"):
        await deployments.duplicates_detect(export_id="20261207", dry_run=False)

    fake_jobs.outcome = BatchTimedOut("may still be running")
    with pytest.raises(BatchTimedOut):
        await deployments.duplicates_detect(export_id="20261207", dry_run=False)

    # A client error means Batch created no job; any other refusal may hide one.
    fake_jobs.submit_error = BatchRequestRejected("HTTP 403: actAs denied")
    with pytest.raises(BatchRequestRejected):
        await deployments.duplicates_detect(export_id="20261207", dry_run=False)
    fake_jobs.submit_error = BatchRejected("HTTP 501")
    with pytest.raises(BatchRejected):
        await deployments.duplicates_detect(export_id="20261207", dry_run=False)

    fake_jobs.active = BatchRejected("jobs.list denied")
    with pytest.raises(BatchRejected):
        await deployments.duplicates_detect(export_id="20261207", dry_run=False)
    assert len(fake_jobs.submitted) == 5

    assert admissions == ["released", "released", "retained", "released", "retained", "released"]
