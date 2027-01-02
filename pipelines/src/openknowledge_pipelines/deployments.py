"""The flows the control VM serves, each reading its settings from the run's environment."""

from __future__ import annotations

import logging
import sys
from collections.abc import AsyncGenerator
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from datetime import UTC, datetime
from functools import partial

from prefect import flow, get_run_logger
from prefect import serve as prefect_serve
from prefect.client.orchestration import get_client
from prefect.client.schemas.actions import DeploymentScheduleCreate, GlobalConcurrencyLimitCreate
from prefect.client.schemas.objects import ConcurrencyLimitConfig, ConcurrencyLimitStrategy
from prefect.client.schemas.schedules import CronSchedule
from prefect.concurrency.asyncio import ConcurrencySlotAcquisitionError, concurrency
from prefect.deployments.runner import RunnerDeployment
from prefect.exceptions import ObjectNotFound
from prefect.types.entrypoint import EntrypointType

from openknowledge_contracts.datasets import ReleaseId
from openknowledge_contracts.sources import SOURCES
from openknowledge_core.duplicates import (
    ALLOWED_DETECT_MACHINE_TYPES,
    DEFAULT_RULE_VERSION,
    DEFAULT_SAMPLE_SEED,
    DetectionRefused,
    DetectJob,
    DetectJobs,
    DetectMachineType,
    ExportDuplicateInputs,
    ExportResult,
)
from openknowledge_core.ingestion import (
    ArchiveRelease,
    ArchiveReleaseResult,
    BatchDiffDownloadResult,
    BatchDownloadResult,
    DownloadDataset,
    DownloadDiff,
    JobOutcome,
    LoadDataset,
    LoadDatasetResult,
    LoadDiff,
    LoadDiffResult,
    OpenAlexLoad,
    OpenAlexLoadResult,
    PinRelease,
    WatchdogResult,
)
from openknowledge_core.ingestion.coordinator import SyncResult
from openknowledge_core.ingestion.errors import (
    BatchRequestRejected,
    DatasetNotInRelease,
    IngestionError,
)
from openknowledge_core.ingestion.families import ArchiveFamily, require_family
from openknowledge_core.ingestion.read_tables import BuildReadTablesResult
from openknowledge_pipelines import admission, bootstrap
from openknowledge_pipelines.flows.duplicates_detect import DetectFlowResult
from openknowledge_pipelines.flows.openalex_load import ReleaseState, check_release, load_release
from openknowledge_pipelines.flows.s2_sync import run_sync
from openknowledge_pipelines.flows.sync_observability import SyncObservation
from openknowledge_pipelines.flows.vector_index import VectorIndexResult
from openknowledge_pipelines.settings import (
    BatchSettings,
    DetectBatchSettings,
    DuplicatesExportSettings,
    LoadSettings,
    OpenAlexBatchSettings,
    OpenAlexSettings,
    ScheduleSettings,
    SyncSettings,
    VectorBatchSettings,
    WatchdogSettings,
)

log = logging.getLogger(__name__)

DEPLOYMENT = "control-vm"
# Keep the existing process budget. Busy downloads fail acquisition promptly to release slots
# for loads and the watchdog; deployment queues alone do not reserve runner capacity.
RUNS_AT_ONCE = 3
S2_LIMIT = "semantic-scholar"
OPENALEX_LIMIT = "openalex"
LOAD_LIMIT = "clickhouse"
QDRANT_LIMIT = "qdrant"
WATCHDOG_CRON = "0 */6 * * *"


def one_qdrant_writer() -> AbstractAsyncContextManager[None]:
    """Serialize Qdrant collection preparation, Batch submission, and alias publication."""
    return concurrency(
        QDRANT_LIMIT, strict=True, max_retries=0, raise_on_lease_renewal_failure=True
    )


def one_s2_user() -> AbstractAsyncContextManager[None]:
    return _one_user(S2_LIMIT)


def one_openalex_archiver() -> AbstractAsyncContextManager[None]:
    """Held through recovery and download, since recovery deletes every queued OpenAlex job."""
    return _one_user(OPENALEX_LIMIT)


def _one_user(limit: str) -> AbstractAsyncContextManager[None]:
    # Keep supervising existing Batch work if global lease renewal fails; deployment
    # leases can still cancel runs. Busy refusals fail and trigger run_failed alerts.
    return concurrency(
        limit,
        strict=True,
        max_retries=0,
        raise_on_lease_renewal_failure=False,
    )


def one_clickhouse_loader(*, wait: bool = True) -> AbstractAsyncContextManager[None]:
    # A missing limit must fail. Keep a load running through a failed renewal so an insert
    # of hours is not interrupted. Sync waits after starting external work; standalone
    # loads refuse busy capacity before admission.
    return concurrency(
        LOAD_LIMIT,
        strict=True,
        max_retries=None if wait else 0,
        raise_on_lease_renewal_failure=False,
    )


def one_clickhouse_reader() -> AbstractAsyncContextManager[None]:
    # Unlike a load, a read stops safely at any point: a failed renewal cancels it, which closes
    # its stream and so its query. The cancel may come after a loader took the slot, so a read
    # that must not overlap a load checks the tables itself as well.
    return concurrency(LOAD_LIMIT, strict=True, max_retries=0, raise_on_lease_renewal_failure=True)


@flow(name="s2-load", persist_result=False)
async def s2_load(command: LoadDataset) -> LoadDatasetResult:
    settings = LoadSettings()  # pyright: ignore[reportCallIssue]  # fields come from the environment
    async with (
        one_clickhouse_loader(wait=False),
        admission.execution(),
        bootstrap.open_load_service(settings) as service,
    ):
        # fn runs the body in this flow run, so its tasks do not start a subflow.
        return await bootstrap.load_flows(service, settings).dataset.fn(command)


@flow(name="s2-load-diff", persist_result=False)
async def s2_load_diff(command: LoadDiff) -> LoadDiffResult:
    settings = LoadSettings()  # pyright: ignore[reportCallIssue]
    async with (
        one_clickhouse_loader(wait=False),
        admission.execution(),
        bootstrap.open_load_service(settings) as service,
    ):
        return await bootstrap.load_flows(service, settings).diff.fn(command)


@flow(name="s2-build-read-tables", persist_result=False, retries=0)
async def s2_build_read_tables(full: bool = False) -> BuildReadTablesResult:
    settings = LoadSettings()  # pyright: ignore[reportCallIssue]
    async with (
        one_clickhouse_loader(wait=False),
        admission.execution(),
        bootstrap.open_read_tables(settings) as edges,
    ):
        return await edges.build(bootstrap.producer(settings), lambda: datetime.now(UTC), full=full)


@flow(name="duplicates-export", persist_result=False, retries=0)
async def duplicates_export(export_id: str) -> ExportResult:
    """Export what duplicate detection reads to GCS, by hand once s2-sync and its index are done.

    It holds the ClickHouse limit, so no load or read-table build runs beside it, refuses at
    once while one does, and stops if it loses the limit. ``export_id`` (``YYYYMMDD``) names
    the export; rerun an unfinished one under the same id, which rewrites its files.
    """
    settings = DuplicatesExportSettings()  # pyright: ignore[reportCallIssue]
    command = ExportDuplicateInputs(bucket=settings.duplicates_bucket, export_id=export_id)
    # The export only reads, awaits each part and ends its query with its stream, and a rerun
    # rewrites the parts, so a failure or a lost lease's cancellation releases admission.
    async with (
        one_clickhouse_reader(),
        admission.execution(release_on_exception=True, release_on_cancel=True),
        bootstrap.open_duplicate_export(settings) as service,
    ):
        return await service.export(command)


@flow(name="duplicates-detect", persist_result=False, retries=0)
async def duplicates_detect(
    export_id: str,
    output_tag: str | None = None,
    max_papers_parts: int | None = None,
    machine_type: DetectMachineType | None = None,
    spot: bool = True,
    dry_run: bool = True,
    bucket: str | None = None,
    image_digest: str | None = None,
    rule_version: str = DEFAULT_RULE_VERSION,
    sample_seed: int = DEFAULT_SAMPLE_SEED,
    manifest_sha256: str | None = None,
    sample_only: bool = False,
    memory_limit: str | None = None,
    python_memory_budget: str | None = None,
    threads: int | None = None,
) -> DetectFlowResult:
    """Submit or dry-run a Cloud Batch duplicate-detection job over a staged GCS export.

    Defaults to ``dry_run=True`` (returns the validated Batch job id and spec without submitting)
    and supports ``max_papers_parts`` for 1-2 part smoke tests before a full-corpus Spot run.
    """
    if machine_type is not None and machine_type not in ALLOWED_DETECT_MACHINE_TYPES:
        raise DetectionRefused(
            f"Unsupported machine_type {machine_type!r}; "
            f"allowed: {', '.join(ALLOWED_DETECT_MACHINE_TYPES)}"
        )
    settings = DetectBatchSettings()  # pyright: ignore[reportCallIssue]
    resolved_bucket = bucket or settings.duplicates_bucket
    if not resolved_bucket:
        raise DetectionRefused(
            "duplicates-detect requires bucket parameter or OKP_DUPLICATES_BUCKET"
        )
    resolved_digest = image_digest or settings.image_digest
    if not resolved_digest:
        raise DetectionRefused(
            "duplicates-detect requires image_digest parameter or OKP_IMAGE_DIGEST"
        )
    job = DetectJob(
        bucket=resolved_bucket,
        export_id=export_id,
        image_digest=resolved_digest,
        rule_version=rule_version,
        sample_seed=sample_seed,
        manifest_sha256=manifest_sha256,
        max_papers_parts=max_papers_parts,
        sample_only=sample_only,
        output_tag=output_tag,
        memory_limit=memory_limit,
        python_memory_budget=python_memory_budget,
        threads=threads,
    )
    if dry_run:
        return await bootstrap.duplicates_detect_flow(
            None, settings, machine_type=machine_type, spot=spot
        ).fn(job, True)
    # Like a Batch download, a failure once a job may have been submitted retains admission,
    # unless the flow refuses because that job ended. One before any submission, or after
    # submissions Batch all refused with a client error, releases it. A cancellation retains it.
    watched: _WatchedDetectJobs | None = None
    async with admission.execution():
        try:
            async with bootstrap.open_detect_jobs(
                settings, machine_type=machine_type, spot=spot
            ) as jobs:
                watched = _WatchedDetectJobs(jobs)
                return await bootstrap.duplicates_detect_flow(
                    watched, settings, machine_type=machine_type, spot=spot
                ).fn(job, False)
        except Exception as exc:
            if watched is not None and watched.submitted and not isinstance(exc, DetectionRefused):
                raise
            failure = exc
    raise failure


class _WatchedDetectJobs:
    """Passes calls on to ``DetectJobs``, noting once a submission may have created a job."""

    def __init__(self, jobs: DetectJobs) -> None:
        self._jobs = jobs
        self.submitted = False

    async def submit_detect(self, job: DetectJob) -> str:
        earlier = self.submitted
        self.submitted = True
        try:
            return await self._jobs.submit_detect(job)
        except BatchRequestRejected:
            self.submitted = earlier
            raise

    async def active_detect_jobs(self, export_id: str) -> list[str]:
        return await self._jobs.active_detect_jobs(export_id)

    async def wait(self, name: str) -> JobOutcome:
        return await self._jobs.wait(name)


async def _download(command: DownloadDataset, family: ArchiveFamily) -> BatchDownloadResult:
    require_family(command.dataset, family)
    settings = BatchSettings()  # pyright: ignore[reportCallIssue]
    async with (
        one_s2_user(),
        admission.execution(),
        bootstrap.open_batch_download(settings) as (service, jobs),
    ):
        result = await bootstrap.batch_download_flows(service, jobs, settings, family).dataset.fn(
            command
        )
        if family != ArchiveFamily.CORE:
            async with bootstrap.open_archive_progress(settings) as progress:
                await progress.finalize(command)
        return result


async def _download_diff(command: DownloadDiff, family: ArchiveFamily) -> BatchDiffDownloadResult:
    require_family(command.dataset, family)
    settings = BatchSettings()  # pyright: ignore[reportCallIssue]
    async with one_s2_user(), admission.execution():
        predecessor = None
        if family != ArchiveFamily.CORE:
            baseline = settings.sync.archives.get(command.dataset) if settings.sync else None
            if baseline is None:
                raise IngestionError("manual archive diff requires OKP_SYNC archive baseline")
            if (baseline.base.dataset, baseline.base.bucket, baseline.base.prefix) != (
                command.dataset,
                command.bucket,
                command.prefix,
            ):
                raise IngestionError("manual diff baseline identifies another dataset/location")
            async with bootstrap.open_archive_progress(settings) as progress:
                predecessor, completed = await progress.manual_diff(
                    baseline.base, baseline.completion, command
                )
                if completed is not None:
                    return completed
        async with bootstrap.open_batch_download(settings) as (service, jobs):
            result = await bootstrap.batch_download_flows(service, jobs, settings, family).diff.fn(
                command
            )
        if family != ArchiveFamily.CORE:
            async with bootstrap.open_archive_progress(settings) as progress:
                await progress.finalize(command, predecessor)
        return result


@flow(name="s2-batch-download", persist_result=False)
async def s2_batch_download(command: DownloadDataset) -> BatchDownloadResult:
    return await _download(command, ArchiveFamily.CORE)


@flow(name="s2-batch-download-diff", persist_result=False)
async def s2_batch_download_diff(command: DownloadDiff) -> BatchDiffDownloadResult:
    return await _download_diff(command, ArchiveFamily.CORE)


@flow(name="s2-batch-download-fulltext", persist_result=False)
async def s2_batch_download_fulltext(command: DownloadDataset) -> BatchDownloadResult:
    return await _download(command, ArchiveFamily.FULLTEXT)


@flow(name="s2-batch-download-fulltext-diff", persist_result=False)
async def s2_batch_download_fulltext_diff(command: DownloadDiff) -> BatchDiffDownloadResult:
    return await _download_diff(command, ArchiveFamily.FULLTEXT)


@flow(name="s2-batch-download-embeddings", persist_result=False)
async def s2_batch_download_embeddings(command: DownloadDataset) -> BatchDownloadResult:
    return await _download(command, ArchiveFamily.EMBEDDINGS)


@flow(name="s2-batch-download-embeddings-diff", persist_result=False)
async def s2_batch_download_embeddings_diff(command: DownloadDiff) -> BatchDiffDownloadResult:
    return await _download_diff(command, ArchiveFamily.EMBEDDINGS)


@flow(name="openalex-load", persist_result=False)
async def openalex_load(
    command: OpenAlexLoad, wait: bool = False, recheck: bool = False
) -> OpenAlexLoadResult:
    """Under the ClickHouse limit, so it never overlaps an S2 load or the read-table build.

    The read tables are built once the core tables load, before the others; the search index
    follows this flow's runs.
    With ``wait``, it queues behind a running S2 sync instead of refusing to start. With
    ``recheck``, it loads and builds only what is still behind once it holds the limit.
    """
    settings = LoadSettings()  # pyright: ignore[reportCallIssue]
    async with (
        one_clickhouse_loader(wait=wait),
        admission.execution(),
        bootstrap.open_load_service(settings) as service,
        bootstrap.open_read_tables(settings) as read_tables,
    ):
        flows = bootstrap.load_flows(
            service, settings, parallelism=settings.openalex_load_parallelism
        )
        return await load_release(
            flows.dataset.fn,
            command,
            lambda: read_tables.build(bootstrap.producer(settings), lambda: datetime.now(UTC)),
            partial(_release_state, settings, prefix=command.prefix, tidy=True)
            if recheck
            else None,
        )


async def _release_state(
    settings: LoadSettings, release: ReleaseId, *, prefix: str, tidy: bool = False
) -> ReleaseState:
    async with bootstrap.open_held_releases(settings, prefix=prefix, tidy=tidy) as (holds, built):
        behind = [name for name in SOURCES["openalex"].contracts if not await holds(name, release)]
        return ReleaseState(behind=tuple(behind), built=await built(release))


async def _tidy(settings: LoadSettings, release: ReleaseId, *, prefix: str) -> None:
    """Drop leftover staging copies, only if the loader lease is free at once.

    A load holding the lease may be filling a fresh, still empty copy.
    """
    try:
        async with one_clickhouse_loader(wait=False), admission.execution():
            await _release_state(settings, release, prefix=prefix, tidy=True)
    except ConcurrencySlotAcquisitionError as exc:
        log.info("leftover staging copies stay until a later check: %s", exc)


@flow(name="openalex-release-check", persist_result=False, retries=0)
async def openalex_release_check(prefix: str = "openalex") -> OpenAlexLoadResult | None:
    """Archive and load OpenAlex's release once it is new, into the bucket the loads read."""
    load_settings = LoadSettings()  # pyright: ignore[reportCallIssue]
    bucket = load_settings.clickhouse_raw_bucket
    settings = OpenAlexSettings()  # pyright: ignore[reportCallIssue]

    async def latest() -> ReleaseId:
        async with admission.execution(), bootstrap.open_openalex_service(settings) as service:
            return (await service.catalog.resolve_release("latest")).release_id

    async def state(release: ReleaseId) -> ReleaseState:
        async with admission.execution():
            return await _release_state(load_settings, release, prefix=prefix)

    async def take(release: ReleaseId) -> OpenAlexLoadResult:
        async with admission.execution(), bootstrap.open_openalex_service(settings) as service:
            await service.pin_release(PinRelease(release=release, bucket=bucket, prefix=prefix))
        await openalex_batch_download(ArchiveRelease(release=release, bucket=bucket, prefix=prefix))
        return await openalex_load(
            OpenAlexLoad(release=release, bucket=bucket, prefix=prefix), wait=True, recheck=True
        )

    return await check_release(latest, state, take, partial(_tidy, load_settings, prefix=prefix))


@flow(name="openalex-batch-download", persist_result=False)
async def openalex_batch_download(command: ArchiveRelease) -> ArchiveReleaseResult:
    """Archive one release, what the load reads first, under its own limit apart from S2's.

    A dataset that fails does not stop the ones after it; the run fails at the end, naming
    each. A registered dataset the release does not list is skipped unless it was asked for.
    """
    datasets = openalex_datasets(command)
    settings = OpenAlexBatchSettings()  # pyright: ignore[reportCallIssue]
    async with (
        one_openalex_archiver(),
        admission.execution(),
        bootstrap.open_openalex_download(settings) as (service, jobs),
    ):
        flows = bootstrap.batch_download_flows(service, jobs, settings, ArchiveFamily.OPENALEX)
        results: list[BatchDownloadResult] = []
        failed: list[str] = []
        for dataset in datasets:
            download = DownloadDataset(
                release=command.release,
                dataset=dataset,
                bucket=command.bucket,
                prefix=command.prefix,
            )
            try:
                results.append(await flows.dataset.fn(download))
            except DatasetNotInRelease as exc:
                if command.dataset is not None:
                    raise
                get_run_logger().warning("%s; skipped", exc)
            except IngestionError as exc:
                failed.append(f"{dataset} ({type(exc).__name__}: {exc})")
        if failed:
            raise IngestionError(
                f"release {command.release} of OpenAlex: {len(failed)} datasets failed, the others "
                f"are archived; rerun to resume: {'; '.join(failed)}"
            )
        return ArchiveReleaseResult(release_id=command.release, datasets=tuple(results))


# Archive the largest entity and its companion datasets first.
_LOADED_FIRST = ("works", "sources", "works-deleted")


def openalex_datasets(command: ArchiveRelease) -> tuple[str, ...]:
    """The datasets to archive: the one asked for, else every registered one, loaded ones first."""
    if command.dataset is not None:
        require_family(command.dataset, ArchiveFamily.OPENALEX)
        return (command.dataset,)
    names = SOURCES["openalex"].datasets
    return (*_LOADED_FIRST, *(name for name in names if name not in _LOADED_FIRST))


@flow(name="s2-sync", persist_result=False, retries=0)
async def s2_sync() -> SyncResult:
    settings = SyncSettings()  # pyright: ignore[reportCallIssue]
    if settings.sync is None:
        raise IngestionError("OKP_SYNC must configure the coordinator bucket and baselines")

    @asynccontextmanager
    async def admitted_source() -> AsyncGenerator[None]:
        # run_sync enters this once, before recovery, and holds it through all loads.
        async with one_s2_user(), admission.execution():
            yield

    observation = SyncObservation(producer=bootstrap.producer(settings))
    try:
        async with bootstrap.open_sync(
            settings, admitted_source, one_clickhouse_loader, read_table_stage=observation.stage
        ) as services:
            return await run_sync(settings.sync, services, observation=observation)
    finally:
        await observation.publish(sys.exception())


def openalex_check_deployment() -> RunnerDeployment:
    """Weekly, and off until enabled: each new release downloads about 800 GB."""
    return RunnerDeployment.from_flow(
        openalex_release_check,
        DEPLOYMENT,
        entrypoint_type=EntrypointType.MODULE_PATH,
        schedules=[
            DeploymentScheduleCreate(
                slug="openalex-release-check",
                schedule=CronSchedule(cron="0 4 * * 1", timezone="Europe/Zurich"),
                active=ScheduleSettings().openalex_check_schedule_enabled,
            )
        ],
        concurrency_limit=1,
    )


def sync_deployment() -> RunnerDeployment:
    settings = ScheduleSettings()
    return RunnerDeployment.from_flow(
        s2_sync,
        DEPLOYMENT,
        entrypoint_type=EntrypointType.MODULE_PATH,
        schedules=[
            DeploymentScheduleCreate(
                slug="s2-sync",
                schedule=CronSchedule(cron="30 1 * * *", timezone="Europe/Zurich"),
                active=settings.sync_schedule_enabled,
            )
        ],
        concurrency_limit=ConcurrencyLimitConfig(
            limit=1,
            collision_strategy=ConcurrencyLimitStrategy.CANCEL_NEW,
        ),
    )


@flow(name="watchdog", persist_result=False)
async def watchdog() -> WatchdogResult:
    settings = WatchdogSettings()  # pyright: ignore[reportCallIssue]
    async with bootstrap.open_watchdog(settings) as service:
        return await bootstrap.watchdog_flow(service, settings).fn()


@flow(name="vector-index-submit", persist_result=False, retries=0)
async def vector_index_submit(only_shard: int | None = None) -> VectorIndexResult:
    """Thin control-VM flow: prepare Qdrant generation, submit Cloud Batch job, and exit."""
    settings = VectorBatchSettings()  # pyright: ignore[reportCallIssue]
    async with one_qdrant_writer():
        return await bootstrap.submit_vector_index(
            settings, one_clickhouse_reader=one_clickhouse_reader, only_shard=only_shard
        )


@flow(name="vector-index-reconcile", persist_result=False, retries=0)
async def vector_index_reconcile(
    collection: str,
    expected_points: int | None = None,
    take_snapshot: bool = False,
) -> VectorIndexResult:
    """Verify Batch completion & shard receipts, finalize/snapshot outside admission, publish."""
    settings = VectorBatchSettings()  # pyright: ignore[reportCallIssue]
    async with one_qdrant_writer():
        return await bootstrap.reconcile_vector_index(
            settings,
            collection=collection,
            expected_points=expected_points,
            take_snapshot=take_snapshot,
        )


def ensure_limits() -> None:
    """Create the global limits the flows take, since a strict limit must exist before a run."""
    with get_client(sync_client=True) as client:
        for name in (S2_LIMIT, OPENALEX_LIMIT, LOAD_LIMIT, QDRANT_LIMIT):
            try:
                client.read_global_concurrency_limit_by_name(name)
            except ObjectNotFound:
                client.create_global_concurrency_limit(
                    GlobalConcurrencyLimitCreate(name=name, limit=1)
                )


def serve() -> None:
    admission.ensure_closed()
    ensure_limits()
    prefect_serve(
        sync_deployment(),
        # One run of each load at a time, held in Prefect's queue, so a second run of the same load
        # holds no serve slot. LOAD_LIMIT keeps both loads and the edge rebuild apart, so no two
        # served runs hit ClickHouse at once. Standalone runs refuse busy capacity; sync waits.
        # The deployment limit gives a running load a lease that Prefect renews every 225 seconds,
        # up to three attempts per renewal, and cancels the run when all three fail. The global
        # limit's raise_on_lease_renewal_failure=False does not cover that lease.
        RunnerDeployment.from_flow(
            s2_load, DEPLOYMENT, entrypoint_type=EntrypointType.MODULE_PATH, concurrency_limit=1
        ),
        RunnerDeployment.from_flow(
            s2_load_diff,
            DEPLOYMENT,
            entrypoint_type=EntrypointType.MODULE_PATH,
            concurrency_limit=1,
        ),
        RunnerDeployment.from_flow(
            s2_build_read_tables,
            DEPLOYMENT,
            entrypoint_type=EntrypointType.MODULE_PATH,
            concurrency_limit=1,
        ),
        # Unscheduled: run by hand until it follows the S2 update.
        RunnerDeployment.from_flow(
            duplicates_export,
            DEPLOYMENT,
            entrypoint_type=EntrypointType.MODULE_PATH,
            concurrency_limit=1,
        ),
        RunnerDeployment.from_flow(
            duplicates_detect,
            DEPLOYMENT,
            entrypoint_type=EntrypointType.MODULE_PATH,
            concurrency_limit=1,
        ),
        # Unscheduled immutable generation vector indexing via Cloud Batch (frozen corpus).
        RunnerDeployment.from_flow(
            vector_index_submit,
            DEPLOYMENT,
            entrypoint_type=EntrypointType.MODULE_PATH,
            concurrency_limit=1,
        ),
        RunnerDeployment.from_flow(
            vector_index_reconcile,
            DEPLOYMENT,
            entrypoint_type=EntrypointType.MODULE_PATH,
            concurrency_limit=1,
        ),
        # Each download deployment queues its own runs. All six compete for S2_LIMIT; busy
        # runs fail promptly so they do not occupy runner slots while waiting globally. The
        # OpenAlex archive takes OPENALEX_LIMIT, so it and an S2 sync never block each other.
        *(
            RunnerDeployment.from_flow(
                download,
                DEPLOYMENT,
                entrypoint_type=EntrypointType.MODULE_PATH,
                concurrency_limit=1,
            )
            for download in (
                s2_batch_download,
                s2_batch_download_diff,
                s2_batch_download_fulltext,
                s2_batch_download_fulltext_diff,
                s2_batch_download_embeddings,
                s2_batch_download_embeddings_diff,
            )
        ),
        RunnerDeployment.from_flow(
            openalex_batch_download,
            DEPLOYMENT,
            entrypoint_type=EntrypointType.MODULE_PATH,
            concurrency_limit=1,
        ),
        RunnerDeployment.from_flow(
            openalex_load,
            DEPLOYMENT,
            entrypoint_type=EntrypointType.MODULE_PATH,
            concurrency_limit=1,
        ),
        openalex_check_deployment(),
        # Every 6 hours, for a log alert; it needs no S2 key, so it takes no limit.
        RunnerDeployment.from_flow(
            watchdog,
            DEPLOYMENT,
            entrypoint_type=EntrypointType.MODULE_PATH,
            schedules=[
                DeploymentScheduleCreate(
                    slug="watchdog",
                    schedule=CronSchedule(cron=WATCHDOG_CRON),
                )
            ],
        ),
        limit=RUNS_AT_ONCE,
    )
