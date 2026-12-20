"""Prefect flow for submitting and supervising Cloud Batch duplicate-detection jobs."""

from __future__ import annotations

from collections.abc import Callable
from types import CoroutineType
from typing import Any

from prefect import Flow, flow, get_run_logger, task
from prefect.cache_policies import NO_CACHE
from pydantic import BaseModel, ConfigDict

from openknowledge_core.duplicates import DetectionRefused, DetectJob, DetectJobs
from openknowledge_core.ingestion import JobOutcome
from openknowledge_pipelines.flows.s2_download import retry_transient


class DetectFlowResult(BaseModel):
    """Structured result returned by the ``duplicates-detect`` Prefect flow."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    export_id: str
    mode: str
    output_tag: str | None = None
    max_papers_parts: int | None = None
    dry_run: bool
    submitted: bool
    job_id: str
    job_name: str | None = None
    outcome: str | None = None
    spec: dict[str, Any]


type DuplicatesDetectFlow = Flow[[DetectJob, bool], CoroutineType[Any, Any, DetectFlowResult]]


def duplicates_detect_flow(
    jobs: DetectJobs | None,
    build_spec: Callable[[DetectJob], tuple[str, dict[str, Any]]],
    *,
    task_retries: int,
    retry_delay_seconds: float,
) -> DuplicatesDetectFlow:
    """Build the Prefect flow wrapping ``DetectJobs`` (``CloudDetectJobs`` in production)."""

    @task(
        name="build-detect-spec",
        cache_policy=NO_CACHE,
        persist_result=False,
    )
    async def prepare_spec(job: DetectJob) -> tuple[str, dict[str, Any]]:
        return build_spec(job)

    @task(
        name="check-active-detect-jobs",
        retries=task_retries,
        retry_delay_seconds=retry_delay_seconds,
        retry_condition_fn=retry_transient,
        cache_policy=NO_CACHE,
        persist_result=False,
    )
    async def check_active(export_id: str) -> list[str]:
        if jobs is None:
            raise DetectionRefused("Batch client is required when dry_run=False")
        return await jobs.active_detect_jobs(export_id)

    @task(
        name="run-detect-job",
        retries=task_retries,
        retry_delay_seconds=retry_delay_seconds,
        retry_condition_fn=retry_transient,
        cache_policy=NO_CACHE,
        persist_result=False,
    )
    async def run_job(job: DetectJob) -> tuple[str, JobOutcome]:
        if jobs is None:
            raise DetectionRefused("Batch client is required when dry_run=False")
        logger = get_run_logger()
        logger.info(
            "Submitting duplicate-detection Batch job (export_id=%s mode=%s operation_id=%s)",
            job.export_id,
            job.mode,
            job.operation_id,
        )
        name = await jobs.submit_detect(job)
        logger.info("Waiting for Batch job %s", name)
        outcome = await jobs.wait(name)
        return name, outcome

    @flow(name="duplicates-detect", persist_result=False)
    async def run_detect(job: DetectJob, dry_run: bool = True) -> DetectFlowResult:
        logger = get_run_logger()
        job_id, spec = await prepare_spec(job)
        if dry_run:
            logger.info(
                "Dry-run validated Batch job %s (export_id=%s mode=%s); not submitting",
                job_id,
                job.export_id,
                job.mode,
            )
            return DetectFlowResult(
                export_id=job.export_id,
                mode=job.mode,
                output_tag=job.effective_output_tag,
                max_papers_parts=job.max_papers_parts,
                dry_run=True,
                submitted=False,
                job_id=job_id,
                job_name=None,
                outcome=None,
                spec=spec,
            )

        active = await check_active(job.export_id)
        if active:
            raise DetectionRefused(
                f"Active duplicate-detection job(s) already exist for export {job.export_id}: "
                f"{', '.join(active)}"
            )
        name, outcome = await run_job(job)
        if outcome is JobOutcome.FAILED:
            raise DetectionRefused(f"Duplicate-detection Batch job {name} failed")
        return DetectFlowResult(
            export_id=job.export_id,
            mode=job.mode,
            output_tag=job.effective_output_tag,
            max_papers_parts=job.max_papers_parts,
            dry_run=False,
            submitted=True,
            job_id=job_id,
            job_name=name,
            outcome=outcome.value,
            spec=spec,
        )

    return run_detect
