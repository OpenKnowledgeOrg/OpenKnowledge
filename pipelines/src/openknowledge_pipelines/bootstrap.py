"""Wires adapters to the core ports for one run, as the only module that imports them."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator, Awaitable, Callable, Iterable
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from datetime import UTC, datetime, timedelta
from functools import partial
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any

from openknowledge_adapters import (
    batch,
    clickhouse,
    gcs,
    openalex,
    opensearch,
    qdrant,
    semantic_scholar,
)
from openknowledge_adapters.clickhouse.embedding_index import write_index
from openknowledge_contracts.datasets import DatasetName, ReleaseId
from openknowledge_contracts.manifests import TRANSFORM_VERSION, ObjectPath, Producer
from openknowledge_contracts.sources import SOURCES
from openknowledge_contracts.vectors import PAPERS_VECTORS, CollectionSpec, VectorContract
from openknowledge_core.citation_intent import CitationIntentScoringService, ScorerUnavailable
from openknowledge_core.duplicates import (
    DetectJob,
    DetectJobs,
    DetectMachineType,
    DuplicateBatchDetection,
    DuplicateDetector,
    DuplicateInputExport,
    DuplicatePublishService,
)
from openknowledge_core.embedding_runs import (
    RUNS,
    EmbedSubmission,
    InputCleanup,
    InputExport,
    JobLimits,
    RunPlanner,
    RunReport,
    RunValidation,
    ShardEmbedding,
    VectorLoad,
)
from openknowledge_core.embedding_runs.models import ValidationReport
from openknowledge_core.embeddings import (
    ConvertJobs,
    EmbeddingConversion,
    EmbeddingIndexLoad,
    EmbeddingVectors,
    lookup_vectors,
)
from openknowledge_core.ingestion import (
    DownloadDatasetService,
    LoadDataset,
    LoadDatasetService,
    ShardJobs,
    WatchdogService,
)
from openknowledge_core.ingestion.archive_progress import ArchiveProgress
from openknowledge_core.ingestion.consumers import ArchiveConsumer
from openknowledge_core.ingestion.coordinator import CORE_ORDER, LARGE_ORDER
from openknowledge_core.ingestion.errors import IngestionError
from openknowledge_core.ingestion.families import ArchiveFamily
from openknowledge_core.ingestion.measurement import LoadObservation
from openknowledge_core.ingestion.ports import LoadTelemetry, ReadTables
from openknowledge_core.ingestion.s2orc_contexts import S2orcContextsLoad
from openknowledge_core.search import IndexPapers, SearchIndexService
from openknowledge_core.search.commands import IndexPapersResult
from openknowledge_core.vectors import (
    VectorArray,
    VectorGenerationManifest,
    VectorIndexService,
    load_corpus_mean,
)
from openknowledge_pipelines.settings import (
    BatchJobSettings,
    BatchSettings,
    CitationIntentSettings,
    ClickHouseSettings,
    CommonSettings,
    DetectBatchSettings,
    DuplicatesExportSettings,
    DuplicatesPublishSettings,
    EmbedBatchSettings,
    EmbedExportSettings,
    LoadSettings,
    OpenAlexBatchSettings,
    OpenAlexSettings,
    PipelineSettings,
    QdrantVectorSettings,
    SearchSettings,
    SyncSettings,
    VectorBatchSettings,
    VectorIndexSettings,
    VectorLoadSettings,
    WatchdogSettings,
)

if TYPE_CHECKING:
    from openknowledge_pipelines.flows.duplicates_detect import DuplicatesDetectFlow
    from openknowledge_pipelines.flows.s2_batch_download import S2BatchDownloadFlows
    from openknowledge_pipelines.flows.s2_download import S2DownloadFlow
    from openknowledge_pipelines.flows.s2_load import S2LoadFlows
    from openknowledge_pipelines.flows.s2_sync import SyncServices
    from openknowledge_pipelines.flows.search_index import SearchIndexResult
    from openknowledge_pipelines.flows.vector_index import VectorIndexResult
    from openknowledge_pipelines.flows.watchdog import WatchdogFlow


@asynccontextmanager
async def open_service(settings: PipelineSettings) -> AsyncGenerator[DownloadDatasetService, None]:
    s2_config = semantic_scholar.SemanticScholarConfig(
        api_key=settings.s2_api_key,
        api_url=settings.s2_api_url,
        request_interval_seconds=settings.s2_request_interval_seconds,
        attempts=settings.s2_attempts,
        backoff_seconds=settings.s2_backoff_seconds,
        timeout_seconds=settings.s2_timeout_seconds,
        download_connect_timeout_seconds=settings.download_connect_timeout_seconds,
        download_read_timeout_seconds=settings.download_read_timeout_seconds,
    )
    async with semantic_scholar.connect(s2_config) as s2, gcs.connect(_gcs(settings)) as store:
        yield DownloadDatasetService(
            catalog=s2.catalog,
            downloads=s2.downloads,
            store=store,
            producer=producer(settings),
            clock=lambda: datetime.now(UTC),
            source=SOURCES["semantic-scholar"],
        )


@asynccontextmanager
async def open_openalex_service(
    settings: OpenAlexSettings,
) -> AsyncGenerator[DownloadDatasetService, None]:
    config = openalex.OpenAlexConfig(
        base_url=settings.openalex_base_url,
        timeout_seconds=settings.openalex_timeout_seconds,
        download_connect_timeout_seconds=settings.download_connect_timeout_seconds,
        download_read_timeout_seconds=settings.download_read_timeout_seconds,
    )
    async with openalex.connect(config) as oa, gcs.connect(_gcs(settings)) as store:
        yield DownloadDatasetService(
            catalog=oa.catalog,
            downloads=oa.downloads,
            store=store,
            producer=producer(settings),
            clock=lambda: datetime.now(UTC),
            source=SOURCES["openalex"],
        )


@asynccontextmanager
async def open_load_service(settings: LoadSettings) -> AsyncGenerator[LoadDatasetService, None]:
    async with (
        gcs.connect(_gcs(settings)) as store,
        clickhouse.connect(_clickhouse(settings, settings.clickhouse_timeout_seconds)) as ch,
    ):
        yield LoadDatasetService(
            store=store,
            tables=ch.tables,
            applied=ch.applied,
            producer=producer(settings),
            clock=lambda: datetime.now(UTC),
        )


@asynccontextmanager
async def open_watchdog(settings: WatchdogSettings) -> AsyncGenerator[WatchdogService, None]:
    config = _clickhouse(settings, settings.watchdog_timeout_seconds)
    async with clickhouse.connect(config) as ch:
        yield WatchdogService(applied=ch.applied, clock=lambda: datetime.now(UTC))


def _gcs(settings: CommonSettings) -> gcs.GcsConfig:
    return gcs.GcsConfig(
        request_timeout_seconds=settings.gcs_request_timeout_seconds,
        min_transfer_rate=settings.gcs_min_transfer_bytes_per_second,
        api_root=settings.gcs_api_root,
    )


def _clickhouse(
    settings: ClickHouseSettings, timeout_seconds: float | None
) -> clickhouse.ClickHouseConfig:
    return clickhouse.ClickHouseConfig(
        url=settings.clickhouse_url,
        user=settings.clickhouse_user,
        password=settings.clickhouse_password,
        raw_bucket=settings.clickhouse_raw_bucket if isinstance(settings, LoadSettings) else None,
        timeout_seconds=timeout_seconds,
    )


def _opensearch(settings: SearchSettings) -> opensearch.OpenSearchConfig:
    return opensearch.OpenSearchConfig(
        url=settings.opensearch_url,
        user=settings.opensearch_user,
        password=settings.opensearch_password,
        timeout_seconds=settings.opensearch_timeout_seconds,
    )


def producer(settings: CommonSettings) -> Producer:
    return Producer(
        transform="verbatim",
        transform_version=TRANSFORM_VERSION,
        software_version=version("openknowledge-pipelines"),
        image_digest=settings.image_digest,
    )


def download_flow(service: DownloadDatasetService, settings: PipelineSettings) -> S2DownloadFlow:
    # Imported here so that `okp s2 pin` and `okp s2 download-shard` never load Prefect.
    from openknowledge_pipelines.flows.s2_download import s2_download_flow

    return s2_download_flow(
        service,
        task_retries=settings.task_retries,
        retry_delay_seconds=settings.task_retry_delay_seconds,
    )


def load_flows(
    service: LoadDatasetService, settings: LoadSettings, *, parallelism: int = 1
) -> S2LoadFlows:
    from openknowledge_pipelines.flows.s2_load import s2_load_flows

    return s2_load_flows(
        service,
        task_retries=settings.task_retries,
        retry_delay_seconds=settings.task_retry_delay_seconds,
        parallelism=parallelism,
    )


def watchdog_flow(service: WatchdogService, settings: WatchdogSettings) -> WatchdogFlow:
    from openknowledge_pipelines.flows import watchdog

    return watchdog.watchdog_flow(
        service,
        max_age=timedelta(days=settings.watchdog_max_age_days),
        task_retries=settings.task_retries,
        retry_delay_seconds=settings.task_retry_delay_seconds,
    )


@asynccontextmanager
async def open_batch_download(
    settings: BatchSettings,
) -> AsyncGenerator[tuple[DownloadDatasetService, ShardJobs], None]:
    config = _batch_config(
        settings,
        parallelism=settings.batch_parallelism,
        secrets={"S2_API_KEY": settings.batch_s2_key_secret},
    )
    async with open_service(settings) as service, batch.connect(config) as jobs:
        yield service, jobs


@asynccontextmanager
async def open_openalex_download(
    settings: OpenAlexBatchSettings,
) -> AsyncGenerator[tuple[DownloadDatasetService, ShardJobs], None]:
    config = _batch_config(settings, parallelism=settings.batch_openalex_parallelism, secrets={})
    async with open_openalex_service(settings) as service, batch.connect(config) as jobs:
        yield service, jobs


def _batch_config(
    settings: BatchJobSettings, *, parallelism: int, secrets: dict[str, str]
) -> batch.BatchConfig:
    return batch.BatchConfig(
        project=settings.batch_project,
        region=settings.batch_region,
        service_account=settings.batch_service_account,
        network=settings.batch_network,
        subnetwork=settings.batch_subnetwork,
        image=f"{settings.batch_image_repository}@{settings.image_digest}",
        machine_type=settings.batch_machine_type,
        parallelism=parallelism,
        provisioning_model=settings.batch_provisioning_model,
        max_run_seconds=settings.batch_max_run_seconds,
        poll_seconds=settings.batch_poll_seconds,
        wait_timeout_seconds=settings.batch_wait_timeout_seconds,
        environment={"OKP_IMAGE_DIGEST": settings.image_digest},
        secrets=secrets,
    )


@asynccontextmanager
async def open_embedding_conversion(
    settings: CommonSettings,
) -> AsyncGenerator[EmbeddingConversion, None]:
    async with gcs.connect(_gcs(settings)) as store:
        yield EmbeddingConversion(store, write_index)


@asynccontextmanager
async def open_index_load(settings: LoadSettings) -> AsyncGenerator[EmbeddingIndexLoad, None]:
    async with (
        gcs.connect(_gcs(settings)) as store,
        clickhouse.connect(_clickhouse(settings, settings.clickhouse_timeout_seconds)) as ch,
    ):
        yield EmbeddingIndexLoad(
            store=store,
            index=ch.locations,
            applied=ch.applied,
            producer=producer(settings),
            clock=lambda: datetime.now(UTC),
        )


@asynccontextmanager
async def open_s2orc_contexts_load(
    settings: LoadSettings,
) -> AsyncGenerator[S2orcContextsLoad, None]:
    async with (
        gcs.connect(_gcs(settings)) as store,
        clickhouse.connect(_clickhouse(settings, settings.clickhouse_timeout_seconds)) as ch,
    ):
        yield S2orcContextsLoad(
            store=store,
            tables=ch.tables,
            contexts=ch.s2orc_contexts,
            applied=ch.applied,
            producer=producer(settings),
            clock=lambda: datetime.now(UTC),
        )


@asynccontextmanager
async def open_vector_lookup(
    settings: ClickHouseSettings,
) -> AsyncGenerator[Callable[[Iterable[int], str], Awaitable[EmbeddingVectors]], None]:
    async with (
        gcs.connect(_gcs(settings)) as store,
        clickhouse.connect(_clickhouse(settings, settings.clickhouse_read_timeout_seconds)) as ch,
    ):
        yield lambda corpusids, bucket: lookup_vectors(corpusids, ch.locations, store, bucket)


@asynccontextmanager
async def open_conversion_jobs(settings: BatchJobSettings) -> AsyncGenerator[ConvertJobs, None]:
    config = _batch_config(settings, parallelism=settings.batch_parallelism, secrets={})
    async with batch.connect(config) as jobs:
        yield jobs


def batch_download_flows(
    service: DownloadDatasetService,
    jobs: ShardJobs,
    settings: BatchJobSettings,
    family: ArchiveFamily = ArchiveFamily.CORE,
) -> S2BatchDownloadFlows:
    from openknowledge_pipelines.flows.s2_batch_download import s2_batch_download_flows

    return s2_batch_download_flows(
        service,
        jobs,
        family=family,
        rounds=settings.task_retries + 1,
        task_retries=settings.task_retries,
        retry_delay_seconds=settings.task_retry_delay_seconds,
    )


@asynccontextmanager
async def open_archive_progress(
    settings: PipelineSettings,
) -> AsyncGenerator[ArchiveProgress, None]:
    async with open_service(settings) as service, gcs.connect(_gcs(settings)) as store:
        yield ArchiveProgress(
            store,
            service,
            producer(settings),
            lambda: datetime.now(UTC),
            SOURCES["semantic-scholar"],
        )


@asynccontextmanager
async def open_sync(
    settings: SyncSettings,
    s2_lease: Callable[[], AbstractAsyncContextManager[None]],
    load_lease: Callable[[], AbstractAsyncContextManager[None]],
    *,
    read_table_stage: Callable[[str], AbstractAsyncContextManager[None]] | None = None,
) -> AsyncGenerator[SyncServices, None]:
    from openknowledge_core.ingestion.families import archive_family
    from openknowledge_pipelines.flows.s2_sync import SyncServices

    async with (
        open_batch_download(settings) as (service, jobs),
        gcs.connect(_gcs(settings)) as store,
        clickhouse.connect(_clickhouse(settings, settings.clickhouse_timeout_seconds)) as ch,
        open_read_tables(settings, stage=read_table_stage) as edges,
    ):
        progress = ArchiveProgress(
            store,
            service,
            producer(settings),
            lambda: datetime.now(UTC),
            SOURCES["semantic-scholar"],
        )
        loader = LoadDatasetService(
            store=store,
            tables=ch.tables,
            applied=ch.applied,
            producer=producer(settings),
            clock=lambda: datetime.now(UTC),
        )
        yield SyncServices(
            jobs=jobs,
            catalog=service.catalog,
            tables=ch.tables,
            applied=ch.applied,
            progress=progress,
            downloads={
                dataset: batch_download_flows(
                    service, jobs, settings, archive_family(dataset, "semantic-scholar")
                )
                for dataset in (*CORE_ORDER, *LARGE_ORDER)
            },
            loads=load_flows(loader, settings),
            s2_lease=s2_lease,
            load_lease=load_lease,
            read_tables=edges,
            build_read_tables=lambda: edges.build(producer(settings), lambda: datetime.now(UTC)),
        )


@asynccontextmanager
async def open_archive_consumer(settings: CommonSettings) -> AsyncGenerator[ArchiveConsumer]:
    async with gcs.connect(_gcs(settings)) as store:
        yield ArchiveConsumer(store, SOURCES["semantic-scholar"])


@asynccontextmanager
async def open_measured_load(
    settings: LoadSettings,
) -> AsyncGenerator[tuple[LoadDatasetService, LoadObservation, LoadTelemetry]]:
    observation = LoadObservation()
    async with (
        gcs.connect(_gcs(settings)) as store,
        clickhouse.connect(_clickhouse(settings, settings.clickhouse_timeout_seconds)) as ch,
    ):
        yield (
            LoadDatasetService(
                store=store,
                tables=ch.tables,
                applied=ch.applied,
                producer=producer(settings),
                clock=lambda: datetime.now(UTC),
                observer=observation,
            ),
            observation,
            ch.telemetry,
        )


@asynccontextmanager
async def open_read_tables(
    settings: LoadSettings,
    *,
    stage: Callable[[str], AbstractAsyncContextManager[None]] | None = None,
) -> AsyncGenerator[ReadTables, None]:
    from openknowledge_pipelines.flows.sync_observability import SyncObservation

    observer = SyncObservation()
    # A full rebuild can outlast the per-object load timeout. Keep the connect timeout.
    async with clickhouse.connect(
        _clickhouse(settings, None),
        read_table_stage=stage or observer.stage,
        read_tables_max_delta_share=settings.read_tables_max_delta_share,
        read_tables_max_delta_keys=settings.read_tables_max_delta_keys,
        read_tables_memory_share=settings.read_tables_memory_share,
    ) as ch:
        yield ch.read_tables


@asynccontextmanager
async def open_held_releases(
    settings: LoadSettings,
    *,
    prefix: str,
    tidy: bool = False,
) -> AsyncGenerator[
    tuple[
        Callable[[DatasetName, ReleaseId], Awaitable[bool]],
        Callable[[ReleaseId], Awaitable[bool]],
    ],
    None,
]:
    """Whether a dataset's table holds a release, and whether OpenAlex built the read tables.

    A table holds a release as LoadDatasetService.holds decides, from the archive under
    ``prefix`` in the raw bucket. ``tidy``, only for a caller holding the loader lease, drops
    the staging copy a table that holds the release has left over.
    """
    async with (
        gcs.connect(_gcs(settings)) as store,
        clickhouse.connect(_clickhouse(settings, settings.clickhouse_timeout_seconds)) as ch,
    ):
        service = LoadDatasetService(
            store=store,
            tables=ch.tables,
            applied=ch.applied,
            producer=producer(settings),
            clock=lambda: datetime.now(UTC),
        )

        async def holds(dataset: DatasetName, release: ReleaseId) -> bool:
            command = LoadDataset(
                release=release,
                dataset=dataset,
                bucket=settings.clickhouse_raw_bucket,
                prefix=prefix,
            )
            return await service.holds(command, tidy=tidy)

        async def built(release: ReleaseId) -> bool:
            return await ch.read_tables.built_from("openalex", release)

        yield holds, built


async def _index_search_part(settings: SearchSettings, command: IndexPapers) -> IndexPapersResult:
    async with (
        clickhouse.connect(_clickhouse(settings, settings.clickhouse_timeout_seconds)) as ch,
        opensearch.connect(_opensearch(settings)) as sink,
    ):
        service = SearchIndexService(source=ch.search, sink=sink, shards=settings.index_shards)
        return await service.index(command)


def _search_part_worker(settings: SearchSettings, command: IndexPapers) -> IndexPapersResult:
    # Never send vendor exceptions, response bodies, or settings over the result pipe.
    try:
        return asyncio.run(_index_search_part(settings, command))
    except IngestionError as exc:
        raise type(exc)(str(exc)) from None
    except Exception:
        raise RuntimeError(
            "Search part failed; inspect source and sink health before resuming"
        ) from None


async def run_search_index(settings: SearchSettings) -> SearchIndexResult:
    from openknowledge_pipelines import admission
    from openknowledge_pipelines.flows.process_parts import PartProcesses
    from openknowledge_pipelines.flows.search_index import run_index

    async with (
        clickhouse.connect(_clickhouse(settings, settings.clickhouse_timeout_seconds)) as ch,
        opensearch.connect(_opensearch(settings)) as sink,
    ):
        service = SearchIndexService(source=ch.search, sink=sink, shards=settings.index_shards)
        workers = PartProcesses(partial(_search_part_worker, settings), settings.index_parallelism)
        try:
            return await run_index(
                service,
                ch.search,
                sink,
                ch.indexed,
                execution=lambda: admission.execution(release_on_exception=True),
                base_parts=settings.index_base_parts,
                diff_parts=settings.index_diff_parts,
                parallelism=settings.index_parallelism,
                index=workers.index,
            )
        finally:
            await workers.close()


@asynccontextmanager
async def open_duplicate_export(
    settings: DuplicatesExportSettings,
) -> AsyncGenerator[DuplicateInputExport, None]:
    limits = clickhouse.ExportLimits(
        read_bytes_per_second=settings.duplicates_read_bytes_per_second,
        direct_io=settings.duplicates_direct_io,
        max_seconds=settings.duplicates_part_seconds,
    )
    # The read timeout for the small queries; each part's download sets its own, longer one.
    timeout = settings.clickhouse_read_timeout_seconds
    async with (
        gcs.connect(_gcs(settings)) as store,
        clickhouse.connect(_clickhouse(settings, timeout), export_limits=limits) as ch,
    ):
        yield DuplicateInputExport(
            store=store,
            source=ch.duplicate_inputs,
            applied=ch.applied,
            producer=producer(settings),
            clock=lambda: datetime.now(UTC),
        )


def open_duplicate_detector() -> DuplicateDetector:
    # Imported here so non-duplicate commands never load DuckDB.
    from openknowledge_adapters import duckdb as duckdb_adapter

    return duckdb_adapter.DuckDbDuplicateDetector()


@asynccontextmanager
async def open_duplicate_batch_detection(
    settings: CommonSettings,
) -> AsyncGenerator[DuplicateBatchDetection, None]:
    async with gcs.connect(_gcs(settings)) as store:
        yield DuplicateBatchDetection(store=store, detector=open_duplicate_detector())


def _detect_batch(
    settings: DetectBatchSettings,
    *,
    machine_type: DetectMachineType | None = None,
    spot: bool | None = None,
) -> batch.DetectBatchConfig:
    provisioning = (
        ("SPOT" if spot else "STANDARD")
        if spot is not None
        else settings.detect_batch_provisioning_model
    )
    return batch.DetectBatchConfig(
        project=settings.batch_project,
        region=settings.batch_region,
        service_account=settings.detect_batch_service_account,
        network=settings.batch_network,
        subnetwork=settings.detect_batch_subnetwork,
        image_repository=settings.detect_batch_image_repository,
        machine_type=machine_type or settings.detect_batch_machine_type,
        provisioning_model=provisioning,
        max_run_seconds=settings.detect_batch_max_run_seconds,
        max_retries=settings.detect_batch_max_retries,
        boot_disk_gb=settings.detect_batch_boot_disk_gb,
        scratch_disk_gb=settings.detect_batch_scratch_disk_gb,
        scratch_mount_path=settings.detect_batch_scratch_mount_path,
    )


def build_detect_spec(
    settings: DetectBatchSettings,
    job: DetectJob,
    *,
    machine_type: DetectMachineType | None = None,
    spot: bool | None = None,
) -> tuple[str, dict[str, Any]]:
    config = _detect_batch(settings, machine_type=machine_type, spot=spot)
    return batch.detect_job_id(job), batch.detect_spec(config, job)


@asynccontextmanager
async def open_detect_jobs(
    settings: DetectBatchSettings,
    *,
    machine_type: DetectMachineType | None = None,
    spot: bool | None = None,
) -> AsyncGenerator[DetectJobs, None]:
    async with batch.connect_detect(
        _detect_batch(settings, machine_type=machine_type, spot=spot)
    ) as jobs:
        yield jobs


def duplicates_detect_flow(
    jobs: DetectJobs | None,
    settings: DetectBatchSettings,
    *,
    machine_type: DetectMachineType | None = None,
    spot: bool | None = None,
) -> DuplicatesDetectFlow:
    from openknowledge_pipelines.flows.duplicates_detect import (
        duplicates_detect_flow as build_flow,
    )

    return build_flow(
        jobs,
        partial(build_detect_spec, settings, machine_type=machine_type, spot=spot),
        task_retries=settings.task_retries,
        retry_delay_seconds=settings.task_retry_delay_seconds,
    )


def open_duplicate_publish_dry_run() -> DuplicatePublishService:
    """Dry-run publisher validating gate reports and Parquet files without ClickHouse."""
    return DuplicatePublishService()


@asynccontextmanager
async def open_duplicate_publish(
    settings: DuplicatesPublishSettings,
) -> AsyncGenerator[DuplicatePublishService, None]:
    async with clickhouse.connect(_clickhouse(settings, settings.clickhouse_timeout_seconds)) as ch:
        yield DuplicatePublishService(ch.duplicate_publisher)


def _embed_limits(settings: EmbedExportSettings) -> clickhouse.ExportLimits:
    return clickhouse.ExportLimits(
        read_bytes_per_second=settings.embed_read_bytes_per_second,
        direct_io=settings.embed_direct_io,
        max_seconds=settings.embed_part_seconds,
    )


@asynccontextmanager
async def open_run_planner(settings: EmbedExportSettings) -> AsyncGenerator[RunPlanner, None]:
    timeout = settings.clickhouse_read_timeout_seconds
    async with (
        gcs.connect(_gcs(settings)) as store,
        clickhouse.connect(
            _clickhouse(settings, timeout), export_limits=_embed_limits(settings)
        ) as ch,
    ):
        yield RunPlanner(store, ch.embedding_inputs, producer(settings), lambda: datetime.now(UTC))


@asynccontextmanager
async def open_input_export(settings: EmbedExportSettings) -> AsyncGenerator[InputExport, None]:
    # The read timeout for the small queries; each shard's download sets its own, longer one.
    timeout = settings.clickhouse_read_timeout_seconds
    async with (
        gcs.connect(_gcs(settings)) as store,
        clickhouse.connect(
            _clickhouse(settings, timeout), export_limits=_embed_limits(settings)
        ) as ch,
    ):
        yield InputExport(
            store=store,
            source=ch.embedding_inputs,
            applied=ch.applied,
            producer=producer(settings),
            clock=lambda: datetime.now(UTC),
        )


def _embed_batch(settings: EmbedBatchSettings, parallelism: int | None) -> batch.EmbedBatchConfig:
    return batch.EmbedBatchConfig(
        project=settings.batch_project,
        region=settings.batch_region,
        service_account=settings.embed_batch_service_account,
        network=settings.batch_network,
        subnetwork=settings.embed_batch_subnetwork,
        image_repository=settings.embed_batch_image_repository,
        machine_type=settings.embed_batch_machine_type,
        provisioning_model=settings.embed_batch_provisioning_model,
        parallelism=parallelism or settings.embed_batch_parallelism,
        max_run_seconds=settings.embed_batch_max_run_seconds,
        max_retries=settings.embed_batch_max_retries,
        boot_disk_gb=settings.embed_batch_boot_disk_gb,
        container_options=settings.embed_batch_container_options,
    )


@asynccontextmanager
async def open_embed_submission(
    settings: EmbedBatchSettings, parallelism: int | None = None
) -> AsyncGenerator[EmbedSubmission, None]:
    limits = JobLimits(
        max_run_seconds=settings.embed_batch_max_run_seconds,
        attempts=settings.embed_batch_max_retries + 1,
    )
    async with (
        gcs.connect(_gcs(settings)) as store,
        batch.connect_embed(_embed_batch(settings, parallelism)) as jobs,
    ):
        yield EmbedSubmission(store, jobs, limits, lambda: datetime.now(UTC))


@asynccontextmanager
async def open_shard_embedding(
    settings: CommonSettings, run: str, attempt: int
) -> AsyncGenerator[ShardEmbedding, None]:
    # Imported here: only the GPU image has torch, so the control VM never loads it.
    from openknowledge_adapters import encoders

    config = RUNS[run]
    encoder_config = encoders.EncoderConfig(
        model_id=config.model_id,
        revision=config.model_revision,
        weights_file=config.weights_file,
        weights_sha256=config.weights_sha256,
        max_tokens=config.max_tokens,
    )
    async with gcs.connect(_gcs(settings)) as store:
        # The task opens the model only for a shard that needs it, and times the load.
        yield ShardEmbedding(
            store=store,
            encoder=lambda: encoders.connect(encoder_config),
            producer=producer(settings),
            clock=lambda: datetime.now(UTC),
            attempt=attempt,
        )


@asynccontextmanager
async def open_run_report(settings: EmbedBatchSettings) -> AsyncGenerator[RunReport, None]:
    async with (
        gcs.connect(_gcs(settings)) as store,
        batch.connect_embed(_embed_batch(settings, None)) as jobs,
    ):
        yield RunReport(store, jobs, lambda: datetime.now(UTC))


@asynccontextmanager
async def open_run_validation(settings: CommonSettings) -> AsyncGenerator[RunValidation, None]:
    async with gcs.connect(_gcs(settings)) as store:
        yield RunValidation(store, lambda: datetime.now(UTC))


@asynccontextmanager
async def open_vector_load(
    settings: VectorLoadSettings, run: str
) -> AsyncGenerator[VectorLoad, None]:
    async with (
        gcs.connect(_gcs(settings)) as store,
        clickhouse.connect(_clickhouse(settings, settings.clickhouse_timeout_seconds)) as ch,
    ):
        yield VectorLoad(store, ch.paper_vectors(run))


@asynccontextmanager
async def open_input_cleanup(settings: CommonSettings) -> AsyncGenerator[InputCleanup, None]:
    async with gcs.connect(_gcs(settings)) as store:
        yield InputCleanup(store)


_ENCODER_MODULES: frozenset[str] = frozenset({"torch", "transformers", "safetensors", "tokenizers"})


@asynccontextmanager
async def open_citation_intent_scorer(
    settings: CitationIntentSettings,
    package_dir: Path,
) -> AsyncGenerator[CitationIntentScoringService, None]:
    # Imported here: only the encoder extra installs torch, so the control VM never loads it.
    try:
        from openknowledge_adapters import citation_intent
    except ModuleNotFoundError as exc:
        top_level = (exc.name or "").split(".", 1)[0]
        if top_level not in _ENCODER_MODULES:
            raise
        raise ScorerUnavailable(
            f"citation-intent scoring requires the openknowledge-adapters encoder extra "
            f"(missing {exc.name!r}; install encoder-cpu or encoder-gpu)"
        ) from None

    config = citation_intent.CitationIntentAdapterConfig(
        package_dir=package_dir,
        device=settings.citation_intent_device,
        batch_size=settings.citation_intent_batch_size,
        require_gpu=settings.citation_intent_require_gpu,
        allow_unapproved=settings.citation_intent_allow_unapproved,
    )
    async with citation_intent.connect(config) as scorer:
        yield CitationIntentScoringService(scorer)


def _qdrant(settings: QdrantVectorSettings) -> qdrant.QdrantConfig:
    return qdrant.QdrantConfig(
        url=settings.qdrant_url,
        api_key=settings.qdrant_api_key,
        ca_cert=settings.qdrant_ca_cert,
        timeout_seconds=settings.qdrant_timeout_seconds,
        upsert_timeout_seconds=settings.qdrant_upsert_timeout_seconds,
        snapshot_timeout_seconds=settings.qdrant_snapshot_timeout_seconds,
        rescore_oversampling=settings.qdrant_rescore_oversampling,
    )


def vector_contract(settings: QdrantVectorSettings) -> VectorContract:
    """Build the runtime ``VectorContract`` from environment settings."""
    return VectorContract(
        name=PAPERS_VECTORS.name,
        version=PAPERS_VECTORS.version,
        alias=PAPERS_VECTORS.alias,
        embedding_run=settings.vector_embedding_run,
        dim=PAPERS_VECTORS.dim,
        distance=PAPERS_VECTORS.distance,
        transform_mode=settings.vector_transform_mode,
        corpus_mean_sha256=settings.vector_corpus_mean_sha256,
        has_abstract_source=PAPERS_VECTORS.has_abstract_source,
        payload_schema_version=PAPERS_VECTORS.payload_schema_version,
        payload_fields=PAPERS_VECTORS.payload_fields,
        collection_spec=CollectionSpec(
            shards=settings.vector_shards,
            vector_datatype=settings.vector_datatype,
            vectors_on_disk=True,
            quantization_mode=settings.vector_quantization_mode,
            quantization_bits=settings.vector_quantization_bits,
            quantization_always_ram=settings.vector_quantization_always_ram,
            use_memory_tiers=settings.vector_use_memory_tiers,
            hnsw_m=PAPERS_VECTORS.collection_spec.hnsw_m,
            hnsw_ef_construct=PAPERS_VECTORS.collection_spec.hnsw_ef_construct,
            hnsw_on_disk=PAPERS_VECTORS.collection_spec.hnsw_on_disk,
            payload_on_disk=PAPERS_VECTORS.collection_spec.payload_on_disk,
            indexing_threshold_bulk=PAPERS_VECTORS.collection_spec.indexing_threshold_bulk,
            indexing_threshold_settled=PAPERS_VECTORS.collection_spec.indexing_threshold_settled,
        ),
    )


def _load_vector_corpus_mean(
    settings: QdrantVectorSettings, contract: VectorContract
) -> VectorArray | None:
    if contract.transform_mode != "corpus_centered":
        return None
    if not settings.vector_corpus_mean_path:
        raise ValueError(
            "OKP_VECTOR_CORPUS_MEAN_PATH is required when OKP_VECTOR_TRANSFORM_MODE=corpus_centered"
        )
    return load_corpus_mean(
        Path(settings.vector_corpus_mean_path),
        dim=contract.dim,
        expected_sha256=contract.corpus_mean_sha256,
    )


def _vector_batch(settings: VectorBatchSettings) -> batch.VectorBatchConfig:
    return batch.VectorBatchConfig(
        project=settings.batch_project,
        region=settings.batch_region,
        service_account=settings.vector_batch_service_account,
        network=settings.batch_network,
        subnetwork=settings.vector_batch_subnetwork,
        image_repository=settings.vector_batch_image_repository,
        qdrant_api_key_secret=settings.vector_batch_qdrant_api_key_secret,
        qdrant_ca_cert_secret=settings.vector_batch_qdrant_ca_cert_secret,
        machine_type=settings.vector_batch_machine_type,
        provisioning_model=settings.vector_batch_provisioning_model,
        parallelism=settings.vector_batch_parallelism,
        max_run_seconds=settings.vector_batch_max_run_seconds,
        max_retries=settings.vector_batch_max_retries,
        boot_disk_gb=settings.vector_batch_boot_disk_gb,
    )


def _vector_export_limits(settings: VectorIndexSettings) -> clickhouse.ExportLimits:
    return clickhouse.ExportLimits(
        read_bytes_per_second=settings.vector_read_bytes_per_second,
        direct_io=False,
        max_seconds=settings.vector_export_part_seconds,
    )


@asynccontextmanager
async def open_vector_metadata_exporter(
    settings: VectorIndexSettings,
) -> AsyncGenerator[clickhouse.ClickHouseVectorSource, None]:
    async with clickhouse.connect(
        _clickhouse(settings, settings.clickhouse_read_timeout_seconds),
        export_limits=_vector_export_limits(settings),
    ) as ch:
        yield ch.vectors


@asynccontextmanager
async def open_vector_shard_service(
    settings: QdrantVectorSettings,
) -> AsyncGenerator[VectorIndexService, None]:
    """Open GCS fp16 shard reader + Qdrant sink for Batch shard workers (no ClickHouse)."""
    contract = vector_contract(settings)
    mean = _load_vector_corpus_mean(settings, contract)
    async with (
        gcs.connect(_gcs(settings)) as store,
        qdrant.connect(_qdrant(settings), contract=contract, corpus_mean=mean) as qd,
    ):
        yield VectorIndexService(
            sink=qd.sink,
            shard_reader=gcs.GcsVectorShardReader(store),
            contract=contract,
            corpus_mean=mean,
            snapshots=qd.sink,
        )


@asynccontextmanager
async def open_vector_service(
    settings: VectorIndexSettings,
) -> AsyncGenerator[tuple[VectorIndexService, clickhouse.ClickHouseVectorIndexed], None]:
    """Open Qdrant sink + ClickHouse progress/source for finalize, inspect, publish, snapshot."""
    contract = vector_contract(settings)
    mean = _load_vector_corpus_mean(settings, contract)
    async with (
        clickhouse.connect(
            _clickhouse(settings, settings.clickhouse_read_timeout_seconds),
            export_limits=_vector_export_limits(settings),
        ) as ch,
        qdrant.connect(_qdrant(settings), contract=contract, corpus_mean=mean) as qd,
    ):
        service = VectorIndexService(
            sink=qd.sink,
            source=ch.vectors,
            contract=contract,
            corpus_mean=mean,
            snapshots=qd.sink,
        )
        yield service, ch.vector_indexed


async def submit_vector_index(
    settings: VectorBatchSettings,
    *,
    one_clickhouse_reader: Callable[[], AbstractAsyncContextManager[None]],
) -> VectorIndexResult:
    from openknowledge_pipelines import admission
    from openknowledge_pipelines.flows.vector_index import submit_vector_generation

    async with (
        gcs.connect(_gcs(settings)) as store,
        open_vector_service(settings) as (service, progress),
        open_vector_metadata_exporter(settings) as exporter,
        batch.connect_vectors(_vector_batch(settings)) as jobs,
    ):
        reader = gcs.GcsVectorShardReader(store)
        raw_report = await reader.read_bytes(
            settings.vector_curated_bucket, settings.vector_validation_report_key
        )
        report = ValidationReport.model_validate_json(raw_report)
        run = await reader.run_config(service.contract.embedding_run)

        async def export_metadata(manifest: VectorGenerationManifest, shard: int) -> None:
            with TemporaryDirectory() as tmp:
                file = Path(tmp) / "metadata.parquet"
                async with (
                    one_clickhouse_reader(),
                    admission.execution(release_on_exception=True, release_on_cancel=True),
                ):
                    await exporter.export_metadata(
                        low=shard * run.shard_width,
                        high=(shard + 1) * run.shard_width - 1,
                        file=file,
                        expected=manifest,
                        include_live_abstract=service.contract.has_abstract_source
                        == "live_paper_abstract_best",
                    )
                path = ObjectPath(
                    bucket=settings.vector_curated_bucket,
                    name=f"{manifest.metadata_prefix}/shard-{shard:06d}.parquet",
                )
                if (
                    await store.create(
                        path, file.read_bytes(), content_type="application/vnd.apache.parquet"
                    )
                    is None
                ):
                    raise IngestionError(
                        f"metadata appeared concurrently at {path}; retry submission"
                    )

        return await submit_vector_generation(
            service,
            progress,
            jobs,
            reader,
            execution=lambda mode: admission.execution(
                release_on_exception=True, release_on_cancel=mode == "read"
            ),
            curated_bucket=settings.vector_curated_bucket,
            artifacts_prefix=settings.vector_artifacts_prefix,
            image_digest=settings.image_digest,
            qdrant_url=str(settings.qdrant_url),
            corpus_mean_key=settings.vector_corpus_mean_key,
            validation_report=report,
            export_metadata=export_metadata,
            target_free_bytes=settings.vector_target_free_bytes,
            min_expected_vectors=settings.vector_min_expected_papers,
            required_free_bytes=settings.vector_required_free_bytes,
        )


async def reconcile_vector_index(
    settings: VectorBatchSettings,
    *,
    collection: str,
    expected_points: int | None = None,
    take_snapshot: bool = False,
) -> VectorIndexResult:
    from openknowledge_pipelines import admission
    from openknowledge_pipelines.flows.vector_index import reconcile_vector_generation

    async with (
        open_vector_service(settings) as (service, progress),
        gcs.connect(_gcs(settings)) as store,
        batch.connect_vectors(_vector_batch(settings)) as jobs,
    ):
        return await reconcile_vector_generation(
            service,
            progress,
            execution=lambda mode: admission.execution(
                release_on_exception=True, release_on_cancel=mode == "read"
            ),
            collection=collection,
            jobs=jobs,
            shard_reader=gcs.GcsVectorShardReader(store),
            curated_bucket=settings.vector_curated_bucket,
            artifacts_prefix=settings.vector_artifacts_prefix,
            expected_points=expected_points,
            min_expected_papers=settings.vector_min_expected_papers,
            take_snapshot=take_snapshot,
            poll_interval_seconds=settings.vector_poll_interval_seconds,
            wait_timeout_seconds=settings.vector_wait_timeout_seconds,
        )
