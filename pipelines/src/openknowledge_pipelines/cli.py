"""The ``okp`` command line, where only the commands that run flows load Prefect."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import struct
from collections.abc import Callable, Coroutine, Mapping
from contextlib import aclosing
from pathlib import Path
from typing import Any, Literal, TextIO, cast
from uuid import UUID

import click
from pydantic import BaseModel, TypeAdapter, ValidationError

from openknowledge_contracts.manifests import BucketName
from openknowledge_core.duplicates import (
    DEFAULT_RULE_VERSION,
    DEFAULT_SAMPLE_SEED,
    DetectBatch,
    DetectDuplicates,
    DetectJob,
    PublishDuplicates,
)
from openknowledge_core.embedding_runs import (
    RUNS,
    CleanupInputs,
    EmbedShard,
    EmbedShards,
    ExportInputs,
    LoadVectors,
    PlanRun,
    ReportRun,
    ValidateRun,
    expand,
)
from openknowledge_core.embedding_runs.commands import MAX_DISK_SHARE
from openknowledge_core.embeddings import (
    VECTOR_DIM,
    ConvertEmbeddings,
    ConvertEmbeddingShard,
    LoadEmbeddingIndex,
)
from openknowledge_core.ingestion import (
    ArchiveRelease,
    DownloadDataset,
    DownloadDiff,
    DownloadShard,
    IngestionError,
    LoadDataset,
    LoadDatasetResult,
    LoadDiff,
    LoadDiffResult,
    OpenAlexLoad,
    OpenAlexLoadResult,
    PinRelease,
)
from openknowledge_core.ingestion.commands import LoadS2orcContexts
from openknowledge_core.ingestion.families import ArchiveFamily, archive_family
from openknowledge_pipelines import bootstrap
from openknowledge_pipelines.settings import (
    BatchJobSettings,
    BatchSettings,
    CitationIntentSettings,
    ClickHouseSettings,
    CommonSettings,
    DetectBatchSettings,
    DuplicatesPublishSettings,
    EmbedBatchSettings,
    EmbedExportSettings,
    LoadSettings,
    OpenAlexBatchSettings,
    OpenAlexSettings,
    PipelineSettings,
    QdrantVectorSettings,
    SearchSettings,
    VectorBatchSettings,
    VectorExportSettings,
    VectorIndexSettings,
    VectorLoadSettings,
    WatchdogSettings,
)

PIN_HELP = "Archive a release's metadata and print it as JSON, with the explicit release_id."
DOWNLOAD_HELP = "Archive a whole dataset through the Prefect flow."
DOWNLOAD_SHARD_HELP = "Archive one shard of a dataset, or one file of its diff, without Prefect."
LOAD_HELP = "Load an archived dataset into its ClickHouse table through the Prefect flow."
LOAD_DIFF_HELP = "Load an archived diff into its ClickHouse table through the Prefect flow."
SERVE_HELP = "Serve the flows the control VM runs, until stopped."
RELEASE_HELP = "The release_id that okp s2 pin printed, such as 2026-10-06."
DATASET_HELP = "Dataset name, such as publication-venues."
PREFIX_HELP = "Folder in the bucket that every object goes under."
OPTION_RULES = {
    "release": "--release must look like 2026-10-06, the release_id that okp s2 pin printed",
    "dataset": (
        "--dataset must look like publication-venues: lowercase letters, digits, hyphens "
        "and underscores"
    ),
    "shard": "--shard must be a whole number like 0, counting the shards in dataset.json from 0",
    "bucket": (
        "--bucket must be a bucket name of 3 to 63 lowercase letters, digits, dots, hyphens "
        "and underscores, without gs://"
    ),
    "prefix": "--prefix must look like semantic-scholar, with no empty, '.' or '..' part",
    "from_release": "--from-release must look like 2026-09-29, the release before --release",
}
CONVERT_RULES = {
    **OPTION_RULES,
    "raw_bucket": OPTION_RULES["bucket"].replace("--bucket", "--raw-bucket"),
    "curated_bucket": OPTION_RULES["bucket"].replace("--bucket", "--curated-bucket"),
    "shard": "--shard must be a whole number like 0, counting the part's archived shards from 0",
}
PIN_RULES = {**OPTION_RULES, "release": "--release must be latest or look like 2026-10-06"}
OA_RELEASE_HELP = "The release date OpenAlex serves now, such as 2026-10-14."
OA_PREFIX = "openalex"
OA_RULES = {
    **OPTION_RULES,
    "release": "--release must look like 2026-10-14, the date okp openalex pin printed",
    "prefix": "--prefix must look like openalex, with no empty, '.' or '..' part",
}
OA_PIN_RULES = {**OA_RULES, "release": "--release must be latest or look like 2026-10-14"}
SETTING_RULES = {
    "OKP_IMAGE_DIGEST": "OKP_IMAGE_DIGEST must be sha256: followed by 64 lowercase hex digits",
    "OKP_S2_API_URL": "OKP_S2_API_URL must be an http or https URL",
    "OKP_CLICKHOUSE_URL": "OKP_CLICKHOUSE_URL must be an http or https URL",
    "OKP_OPENSEARCH_URL": (
        "OKP_OPENSEARCH_URL must be an http or https URL without a user or password"
    ),
    "OKP_QDRANT_URL": (
        "OKP_QDRANT_URL requires HTTPS outside localhost and must not contain credentials"
    ),
}
MISSING_KEY = (
    "S2_API_KEY is not set; keep it in ~/.config/openknowledge/.env and run okp through "
    "uv run --env-file ~/.config/openknowledge/.env"
)


def _default(kind: type[BaseModel], field: str) -> object:
    return kind.model_fields[field].default


@click.group()
def main() -> None:
    """OpenKnowledge pipelines."""


@main.group()
def s2() -> None:
    """Semantic Scholar datasets."""


@s2.command(help=PIN_HELP, short_help=PIN_HELP)
@click.option(
    "--release",
    default=_default(PinRelease, "release"),
    show_default=True,
    help="Release id, or latest.",
)
@click.option("--bucket", required=True, help="Target bucket name, without gs://.")
@click.option(
    "--prefix", default=_default(PinRelease, "prefix"), show_default=True, help=PREFIX_HELP
)
def pin(release: str, bucket: str, prefix: str) -> None:
    command = _command(PinRelease, PIN_RULES, release=release, bucket=bucket, prefix=prefix)
    settings = _settings(PipelineSettings)

    async def run() -> BaseModel:
        async with bootstrap.open_service(settings) as service:
            return await service.pin_release(command)

    _run(run)


@s2.command(help=DOWNLOAD_HELP, short_help=DOWNLOAD_HELP)
@click.option("--release", required=True, help=RELEASE_HELP)
@click.option("--dataset", required=True, help=DATASET_HELP)
@click.option("--bucket", required=True, help="Target bucket name, without gs://.")
@click.option(
    "--prefix", default=_default(DownloadDataset, "prefix"), show_default=True, help=PREFIX_HELP
)
def download(release: str, dataset: str, bucket: str, prefix: str) -> None:
    command = _command(
        DownloadDataset,
        OPTION_RULES,
        release=release,
        dataset=dataset,
        bucket=bucket,
        prefix=prefix,
    )
    settings = _settings(PipelineSettings)

    async def run() -> BaseModel:
        async with bootstrap.open_service(settings) as service:
            return await bootstrap.download_flow(service, settings)(command)

    _run(run)


def _archive(command: DownloadDataset | DownloadDiff) -> None:
    try:
        family = archive_family(command.dataset, "semantic-scholar")
    except ValueError as exc:
        raise click.UsageError(str(exc)) from None
    from openknowledge_pipelines import deployments

    _require_managed_server((deployments.S2_LIMIT,))
    _settings(BatchSettings)

    async def run() -> BaseModel:
        if isinstance(command, DownloadDiff):
            diff_routes = {
                ArchiveFamily.CORE: deployments.s2_batch_download_diff,
                ArchiveFamily.FULLTEXT: deployments.s2_batch_download_fulltext_diff,
                ArchiveFamily.EMBEDDINGS: deployments.s2_batch_download_embeddings_diff,
            }
            return await diff_routes[family](command)
        routes = {
            ArchiveFamily.CORE: deployments.s2_batch_download,
            ArchiveFamily.FULLTEXT: deployments.s2_batch_download_fulltext,
            ArchiveFamily.EMBEDDINGS: deployments.s2_batch_download_embeddings,
        }
        return await routes[family](command)

    _run_managed(run)


def _require_managed_server(required_limits: tuple[str, ...]) -> None:
    from httpx import ConnectError, TimeoutException
    from prefect.client.orchestration import get_client
    from prefect.exceptions import ObjectNotFound
    from prefect.settings import PREFECT_API_URL

    if not PREFECT_API_URL.value():
        raise click.ClickException(
            "Managed commands require the shared control VM Prefect server; configure "
            "PREFECT_API_URL in the environment or Prefect profile before retrying."
        )

    # Validate configuration before a decorated flow can log a missing-limit traceback.
    # This does not reserve capacity; strict acquisition in the flow remains authoritative.
    with get_client(sync_client=True) as client:
        for name in required_limits:
            try:
                client.read_global_concurrency_limit_by_name(name)
            except (ConnectError, TimeoutException):
                raise click.ClickException(
                    "Cannot reach the configured shared control API. Check network access, "
                    "the server and the effective PREFECT_API_URL setting, then retry."
                ) from None
            except ObjectNotFound:
                raise click.ClickException(
                    f"Required shared Prefect limit {name!r} is missing. Check that "
                    "PREFECT_API_URL selects the shared control VM server and run okp serve "
                    "there to create its limits before retrying."
                ) from None


def _run_managed(run: Callable[[], Coroutine[Any, Any, BaseModel]]) -> None:
    from prefect.concurrency.asyncio import ConcurrencySlotAcquisitionError

    from openknowledge_pipelines.admission import AdmissionError

    try:
        _run(run, admission_required=False)
    except AdmissionError as exc:
        raise click.ClickException(str(exc)) from None
    except ConcurrencySlotAcquisitionError as exc:
        raise click.ClickException(
            "Cannot acquire the required shared Prefect limits. Check the shared control VM "
            "Prefect server and that its limits exist; if occupied, retry when free. "
            f"{exc}"
        ) from None


def _archive_options(function: Callable[..., None]) -> Callable[..., None]:
    for option in (
        click.option("--release", required=True, help=RELEASE_HELP),
        click.option("--from-release", help="Archive this explicit diff instead of a base."),
        click.option("--bucket", required=True),
        click.option("--prefix", default="semantic-scholar", show_default=True),
    ):
        function = option(function)
    return function


def _archive_dataset(
    dataset: str, release: str, from_release: str | None, bucket: str, prefix: str
) -> None:
    values = dict(release=release, dataset=dataset, bucket=bucket, prefix=prefix)
    command = (
        _command(DownloadDiff, OPTION_RULES, from_release=from_release, **values)
        if from_release is not None
        else _command(DownloadDataset, OPTION_RULES, **values)
    )
    _archive(command)


@s2.command("archive-fulltext", help="Archive s2orc_v2 base or explicit diff through Batch.")
@_archive_options
def archive_fulltext(release: str, from_release: str | None, bucket: str, prefix: str) -> None:
    _archive_dataset("s2orc_v2", release, from_release, bucket, prefix)


@s2.command(
    "archive-specter2", help="Archive embeddings-specter_v2 base or explicit diff through Batch."
)
@_archive_options
def archive_specter2(release: str, from_release: str | None, bucket: str, prefix: str) -> None:
    _archive_dataset("embeddings-specter_v2", release, from_release, bucket, prefix)


@s2.command(
    "adopt-archive-base", help="Validate an existing base and create its immutable completion."
)
@click.option("--dataset", required=True)
@click.option("--release", required=True)
@click.option("--bucket", required=True)
@click.option("--prefix", default="semantic-scholar", show_default=True)
def adopt_archive_base(dataset: str, release: str, bucket: str, prefix: str) -> None:
    command = _command(
        DownloadDataset,
        OPTION_RULES,
        dataset=dataset,
        release=release,
        bucket=bucket,
        prefix=prefix,
    )
    if archive_family(dataset, "semantic-scholar") == ArchiveFamily.CORE:
        raise click.UsageError("core progress uses applied releases")
    settings = _settings(PipelineSettings)

    async def run() -> BaseModel:
        async with bootstrap.open_archive_progress(settings) as progress:
            return await progress.finalize(command)

    _run(run)


@s2.command(
    "verify-base-manifest",
    help="Validate a completed base and print its pinned manifest reference.",
)
@click.option("--dataset", required=True)
@click.option("--release", required=True)
@click.option("--bucket", required=True)
@click.option("--prefix", default="semantic-scholar", show_default=True)
def verify_base_manifest(dataset: str, release: str, bucket: str, prefix: str) -> None:
    command = _command(
        DownloadDataset,
        OPTION_RULES,
        dataset=dataset,
        release=release,
        bucket=bucket,
        prefix=prefix,
    )
    settings = _settings(PipelineSettings)

    async def run() -> BaseModel:
        from openknowledge_core.ingestion.models import dataset_file_path

        async with bootstrap.open_archive_progress(settings) as progress:
            path = dataset_file_path(
                command.bucket, command.prefix, command.release, command.dataset, "manifest.json"
            )
            reference = await progress.reference(path)
            await progress.baseline_manifest(reference, dataset, bucket, prefix)
            return reference

    _run(run, admission_required=False)


@s2.command(
    "build-read-tables",
    help=(
        "Bring the ClickHouse read tables current: in place from diffs when possible, "
        "else rebuild. --full always rebuilds."
    ),
)
@click.option("--full", is_flag=True, help="Always rebuild instead of updating in place.")
def build_read_tables(full: bool) -> None:
    from openknowledge_pipelines import deployments

    _require_managed_server((deployments.LOAD_LIMIT,))
    _settings(LoadSettings)
    _run_managed(lambda: deployments.s2_build_read_tables(full=full))


@s2.command("sync", help="Run one coordinator cycle using OKP_SYNC configuration.")
def sync() -> None:
    from openknowledge_pipelines import deployments

    _require_managed_server((deployments.S2_LIMIT, deployments.LOAD_LIMIT))
    _run_managed(deployments.s2_sync)


@s2.command("download-shard", help=DOWNLOAD_SHARD_HELP, short_help=DOWNLOAD_SHARD_HELP)
@click.option("--release", required=True, help=RELEASE_HELP)
@click.option("--dataset", required=True, help=DATASET_HELP)
@click.option(
    "--shard",
    required=True,
    envvar="OKP_SHARD",
    metavar="N",
    help="Index into the dataset's archived inventory, dataset.json; Batch tasks set OKP_SHARD.",
)
@click.option("--bucket", required=True, help="Target bucket name, without gs://.")
@click.option(
    "--prefix", default=_default(DownloadShard, "prefix"), show_default=True, help=PREFIX_HELP
)
@click.option(
    "--from-release",
    help="For a diff file: the release the diff starts from, right before --release.",
)
@click.option(
    "--part",
    type=click.Choice(["updates", "deletes"]),
    help="For a diff file: whether --shard counts the diff's update or delete files.",
)
def download_shard(
    release: str,
    dataset: str,
    shard: str,
    bucket: str,
    prefix: str,
    from_release: str | None,
    part: str | None,
) -> None:
    command = _command(
        DownloadShard,
        OPTION_RULES,
        release=release,
        dataset=dataset,
        shard=shard,
        bucket=bucket,
        prefix=prefix,
        from_release=from_release,
        part=part,
    )
    settings = _settings(PipelineSettings)

    async def run() -> BaseModel:
        async with bootstrap.open_service(settings) as service:
            return await service.archive_shard_at(command)

    _run(run, admission_required=not _batch_worker(command.shard))


@main.group()
def openalex() -> None:
    """OpenAlex snapshots."""


@openalex.command("pin", help="Archive the manifest of OpenAlex's release and print it as JSON.")
@click.option("--release", default="latest", show_default=True, help="Release date, or latest.")
@click.option("--bucket", required=True, help="Target bucket name, without gs://.")
@click.option("--prefix", default=OA_PREFIX, show_default=True, help=PREFIX_HELP)
def openalex_pin(release: str, bucket: str, prefix: str) -> None:
    command = _command(PinRelease, OA_PIN_RULES, release=release, bucket=bucket, prefix=prefix)
    settings = _settings(OpenAlexSettings)

    async def run() -> BaseModel:
        async with bootstrap.open_openalex_service(settings) as service:
            return await service.pin_release(command)

    _run(run)


@openalex.command(
    "archive",
    help=(
        "Archive every dataset of a release through Batch, works first, or only --dataset. "
        "Rerun it to resume."
    ),
)
@click.option("--release", required=True, help=OA_RELEASE_HELP)
@click.option("--bucket", required=True, help="Target bucket name, without gs://.")
@click.option("--prefix", default=OA_PREFIX, show_default=True, help=PREFIX_HELP)
@click.option("--dataset", help="Archive only this dataset, such as works-deleted.")
def openalex_archive(release: str, bucket: str, prefix: str, dataset: str | None) -> None:
    command = _command(
        ArchiveRelease,
        OA_RULES,
        release=release,
        bucket=bucket,
        prefix=prefix,
        dataset=dataset,
    )
    from openknowledge_pipelines import deployments

    try:
        deployments.openalex_datasets(command)
    except ValueError as exc:
        raise click.UsageError(str(exc)) from None
    _require_managed_server((deployments.OPENALEX_LIMIT,))
    _settings(OpenAlexBatchSettings)
    _run_managed(lambda: deployments.openalex_batch_download(command))


@openalex.command(
    "load",
    help=(
        "Load an archived release into the OpenAlex tables through the Prefect flow. "
        "Rerun it to resume."
    ),
)
@click.option("--release", required=True, help=OA_RELEASE_HELP)
@click.option("--bucket", required=True, help="Bucket holding the archive, without gs://.")
@click.option("--prefix", default=OA_PREFIX, show_default=True, help=PREFIX_HELP)
@click.option("--dataset", multiple=True, help="Load only this dataset. Repeat to select more.")
def openalex_load(release: str, bucket: str, prefix: str, dataset: tuple[str, ...]) -> None:
    command = _command(
        OpenAlexLoad, OA_RULES, release=release, bucket=bucket, prefix=prefix, datasets=dataset
    )
    settings = _settings(LoadSettings)

    async def run() -> OpenAlexLoadResult:
        from openknowledge_pipelines.flows.openalex_load import load_release

        async with bootstrap.open_load_service(settings) as service:
            flows = bootstrap.load_flows(
                service, settings, parallelism=settings.openalex_load_parallelism
            )
            return await load_release(flows.dataset, command)

    _run_load(run)


@openalex.command("download-shard", help=DOWNLOAD_SHARD_HELP, short_help=DOWNLOAD_SHARD_HELP)
@click.option("--release", required=True, help=OA_RELEASE_HELP)
@click.option("--dataset", required=True, help=DATASET_HELP)
@click.option(
    "--shard",
    required=True,
    envvar="OKP_SHARD",
    metavar="N",
    help="Index into the dataset's archived inventory, dataset.json; Batch tasks set OKP_SHARD.",
)
@click.option("--bucket", required=True, help="Target bucket name, without gs://.")
@click.option("--prefix", default=OA_PREFIX, show_default=True, help=PREFIX_HELP)
def openalex_download_shard(
    release: str, dataset: str, shard: str, bucket: str, prefix: str
) -> None:
    command = _command(
        DownloadShard,
        OA_RULES,
        release=release,
        dataset=dataset,
        shard=shard,
        bucket=bucket,
        prefix=prefix,
    )
    settings = _settings(OpenAlexSettings)

    async def run() -> BaseModel:
        async with bootstrap.open_openalex_service(settings) as service:
            return await service.archive_shard_at(command)

    _run(run, admission_required=not _batch_worker(command.shard))


def _batch_worker(shard: int) -> bool:
    try:
        operation = os.environ["OKP_BATCH_OPERATION_ID"]
        index = int(os.environ["BATCH_TASK_INDEX"])
        count = int(os.environ["BATCH_TASK_COUNT"])
        selected = int(os.environ["OKP_SHARD"])
        return UUID(operation).hex == operation and 0 <= index < count and selected == shard
    except (KeyError, ValueError):
        return False


@s2.command(help=LOAD_HELP, short_help=LOAD_HELP)
@click.option("--release", required=True, help=RELEASE_HELP)
@click.option("--dataset", required=True, help=DATASET_HELP)
@click.option("--bucket", required=True, help="Bucket holding the archive, without gs://.")
@click.option(
    "--prefix", default=_default(LoadDataset, "prefix"), show_default=True, help=PREFIX_HELP
)
@click.option(
    "--measurement-report",
    type=click.Path(dir_okay=False, path_type=Path),
    help="Write measurements for this one load to a new JSON file.",
)
@click.option(
    "--measurement-kind",
    type=click.Choice(["explicit-load", "synthetic-validation"]),
    default="explicit-load",
    show_default=True,
)
def load(
    release: str,
    dataset: str,
    bucket: str,
    prefix: str,
    measurement_report: Path | None = None,
    measurement_kind: Literal["explicit-load", "synthetic-validation"] = "explicit-load",
) -> None:
    command = _command(
        LoadDataset,
        OPTION_RULES,
        release=release,
        dataset=dataset,
        bucket=bucket,
        prefix=prefix,
    )
    settings = _settings(LoadSettings)

    async def run() -> LoadDatasetResult:
        async with bootstrap.open_load_service(settings) as service:
            return await bootstrap.load_flows(service, settings).dataset(command)

    if measurement_report is None:
        _run_load(run)
    else:
        from openknowledge_pipelines.flows.measure_load import measured_load

        async def measured(report_file: TextIO) -> LoadDatasetResult:
            async with bootstrap.open_measured_load(settings) as (service, observation, telemetry):
                return await measured_load(
                    lambda: bootstrap.load_flows(service, settings).dataset(command),
                    command=command,
                    observation=observation,
                    telemetry=telemetry,
                    report_file=report_file,
                    validation_kind=measurement_kind,
                    warn=lambda message: click.echo(message, err=True),
                )

        path = measurement_report.resolve()
        try:
            report_file = path.open("x", encoding="utf-8")
        except OSError as exc:
            raise click.ClickException(
                f"Cannot create measurement report ({type(exc).__name__}); "
                "choose a new writable file"
            ) from None
        try:
            _run_load(lambda: measured(report_file))
        finally:
            try:
                report_file.close()
            except OSError as exc:
                click.echo(f"Measurement report close failed ({type(exc).__name__}).", err=True)


@s2.command("load-diff", help=LOAD_DIFF_HELP, short_help=LOAD_DIFF_HELP)
@click.option(
    "--from-release",
    required=True,
    help="The release the diff starts from, right before --release.",
)
@click.option("--release", required=True, help=RELEASE_HELP)
@click.option("--dataset", required=True, help=DATASET_HELP)
@click.option("--bucket", required=True, help="Bucket holding the archive, without gs://.")
@click.option("--prefix", default=_default(LoadDiff, "prefix"), show_default=True, help=PREFIX_HELP)
def load_diff(from_release: str, release: str, dataset: str, bucket: str, prefix: str) -> None:
    command = _command(
        LoadDiff,
        OPTION_RULES,
        from_release=from_release,
        release=release,
        dataset=dataset,
        bucket=bucket,
        prefix=prefix,
    )
    settings = _settings(LoadSettings)

    async def run() -> LoadDiffResult:
        async with bootstrap.open_load_service(settings) as service:
            return await bootstrap.load_flows(service, settings).diff(command)

    _run_load(run)


@s2.command(
    "load-s2orc-contexts",
    help="Replace s2orc_citation_contexts with the sentences of a finished S2ORC v2 join.",
)
@click.option("--bucket", required=True, help="Bucket holding the join's output.")
@click.option("--prefix", required=True, help="Folder of the join that holds its success.json.")
@click.option(
    "--expect-mentions",
    required=True,
    type=click.IntRange(min=1),
    help="Mentions the whole join brings; any other total is refused.",
)
def load_s2orc_contexts(bucket: str, prefix: str, expect_mentions: int) -> None:
    rules = {**OPTION_RULES, "prefix": "--prefix must be a folder with no empty, '.' or '..' part"}
    command = _command(
        LoadS2orcContexts, rules, bucket=bucket, prefix=prefix, expect_mentions=expect_mentions
    )
    settings = _settings(LoadSettings)

    async def run() -> BaseModel:
        async with bootstrap.open_s2orc_contexts_load(settings) as service:
            return await service.load(command)

    _run_load(run)


@main.group()
def embeddings() -> None:
    """SPECTER2 vectors as flat Float32 files with a corpusid index, and embedding runs."""


def _convert_options(function: Callable[..., None]) -> Callable[..., None]:
    for option in (
        click.option("--release", required=True, help=RELEASE_HELP),
        click.option("--from-release", help="Convert this explicit diff instead of a base."),
        click.option(
            "--part",
            type=click.Choice(["updates", "deletes"]),
            help="With --from-release: the diff part to convert.",
        ),
        click.option("--raw-bucket", required=True, help="Bucket holding the archive."),
        click.option("--prefix", default="semantic-scholar", show_default=True, help=PREFIX_HELP),
        click.option("--curated-bucket", required=True, help="Bucket the converted files go to."),
    ):
        function = option(function)
    return function


@embeddings.command(
    "convert", help="Convert each archived shard not yet converted, one Batch task per shard."
)
@_convert_options
def convert(**options: str | None) -> None:
    command = _command(ConvertEmbeddings, CONVERT_RULES, **options)
    from openknowledge_pipelines import admission, deployments

    _require_managed_server((deployments.S2_LIMIT,))
    settings = _settings(BatchJobSettings)

    async def run() -> BaseModel:
        async with (
            deployments.one_s2_user(),
            admission.execution(),
            bootstrap.open_embedding_conversion(settings) as service,
            bootstrap.open_conversion_jobs(settings) as jobs,
        ):
            return await service.convert(command, jobs)

    _run_managed(run)


@embeddings.command("convert-shard", help="Convert one archived shard, without Prefect.")
@_convert_options
@click.option(
    "--shard",
    required=True,
    envvar="OKP_SHARD",
    metavar="N",
    help="Index into the part's archive manifest; Batch tasks set OKP_SHARD.",
)
def convert_shard(shard: str, **options: str | None) -> None:
    command = _command(ConvertEmbeddingShard, CONVERT_RULES, shard=shard, **options)
    settings = _settings(CommonSettings)

    async def run() -> BaseModel:
        async with bootstrap.open_embedding_conversion(settings) as service:
            return await service.convert_shard(command)

    _run(run, admission_required=not _batch_worker(command.shard))


@embeddings.command(
    "load-index", help="Load the location index of a converted base, or a whole converted diff."
)
@click.option("--release", required=True, help=RELEASE_HELP)
@click.option("--from-release", help="Load this explicit diff, both parts, instead of a base.")
@click.option("--raw-bucket", required=True, help="Bucket holding the archive.")
@click.option("--prefix", default="semantic-scholar", show_default=True, help=PREFIX_HELP)
@click.option("--curated-bucket", required=True, help="Bucket holding the converted files.")
def load_index(**options: str | None) -> None:
    command = _command(LoadEmbeddingIndex, CONVERT_RULES, **options)
    settings = _settings(LoadSettings)

    async def run() -> BaseModel:
        async with bootstrap.open_index_load(settings) as service:
            return await service.load(command)

    _run_load(run)


@embeddings.command(
    "lookup", help="Print the vector of each paper as a JSON line, and a count of those missing."
)
@click.option("--id", "ids", type=click.IntRange(0, 2**64 - 1), multiple=True, help="Corpus ID.")
@click.option(
    "--ids-file",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="A file of corpus IDs, one per line.",
)
@click.option("--curated-bucket", required=True, help="Bucket holding the converted files.")
def lookup(ids: tuple[int, ...], ids_file: Path | None, curated_bucket: str) -> None:
    if not ids and ids_file is None:
        raise click.UsageError("give --id or --ids-file")
    try:
        TypeAdapter(BucketName).validate_python(curated_bucket)
    except ValidationError:
        raise click.UsageError(CONVERT_RULES["curated_bucket"]) from None
    rule = "--ids-file must hold one corpus ID per line"
    try:
        words = ids_file.read_text(encoding="utf-8").split() if ids_file else []
    except UnicodeDecodeError:
        raise click.UsageError(rule) from None
    # A UInt64 has at most 20 digits; int() refuses far longer ones with a traceback.
    if not all(
        word.isascii() and word.isdigit() and len(word) <= 20 and int(word) < 2**64
        for word in words
    ):
        raise click.UsageError(rule)
    settings = _settings(ClickHouseSettings)

    async def run() -> None:
        async with bootstrap.open_vector_lookup(settings) as vectors_of:
            found = await vectors_of([*ids, *map(int, words)], curated_bucket)
        for corpusid, vector in found.vectors.items():
            values = struct.unpack(f"<{VECTOR_DIM}f", vector)
            click.echo(json.dumps({"corpusid": corpusid, "vector": values}))
        release = found.release or "none"
        click.echo(
            f"release={release} found={len(found.vectors)} missing={len(found.missing)}", err=True
        )

    try:
        asyncio.run(run())
    except IngestionError as exc:
        raise click.ClickException(str(exc)) from None


RUN_HELP = f"The embedding run, one of {', '.join(sorted(RUNS))}; its config is in the code."
SHARDS_HELP = "pilot, rest (all but the pilot), all, or shards and ranges such as 15,100-199."
RUN_RULES = {
    **OPTION_RULES,
    "run": f"--run must be one of {', '.join(sorted(RUNS))}",
    "shards": "--shards must be pilot, rest, all, or shards and ranges such as 15,100-199",
    "shard": "--shard must be a whole number like 15, a shard of the run's plan",
    "image_digest": "--image-digest must look like sha256: followed by 64 hex digits",
    "max_tasks": "--max-tasks must be a whole number above 0",
    "max_vm_hours": "--max-vm-hours must be a number above 0",
    "name": "--name must be lowercase letters, digits and hyphens, such as pilot",
    "validation": "--validation must be lowercase letters, digits and hyphens, such as all",
}


def _run_options(function: Callable[..., None]) -> Callable[..., None]:
    for option in (
        click.option("--run", "run_id", required=True, help=RUN_HELP),
        click.option(
            "--bucket",
            required=True,
            envvar="OKP_EMBED_BUCKET",
            help="The bucket holding embeddings/<run>/; OKP_EMBED_BUCKET on the control VM.",
        ),
    ):
        function = option(function)
    return function


@embeddings.command("plan", help="Fix the run's shards over the whole corpus, once.")
@_run_options
def plan_run(run_id: str, bucket: str) -> None:
    command = _command(PlanRun, RUN_RULES, run=run_id, bucket=bucket)
    _run_clickhouse_read(lambda settings: bootstrap.open_run_planner(settings), command)


@embeddings.command(
    "export", help="Export the text of each selected shard that has no valid input receipt."
)
@_run_options
@click.option("--shards", required=True, help=SHARDS_HELP)
def export_inputs(run_id: str, bucket: str, shards: str) -> None:
    command = _command(ExportInputs, RUN_RULES, run=run_id, bucket=bucket, shards=shards)
    _run_clickhouse_read(lambda settings: bootstrap.open_input_export(settings), command)


def _run_clickhouse_read(
    opener: Callable[[EmbedExportSettings], Any], command: PlanRun | ExportInputs
) -> None:
    """Hold the ClickHouse limit, so no load runs beside the read, and admission."""
    from openknowledge_pipelines import admission, deployments

    _require_managed_server((deployments.LOAD_LIMIT,))
    settings = _settings(EmbedExportSettings)

    async def run() -> BaseModel:
        # A read stops safely, and a rerun skips what has receipts, so a failure or a lost
        # lease's cancellation releases admission.
        async with (
            deployments.one_clickhouse_reader(),
            admission.execution(release_on_exception=True, release_on_cancel=True),
            opener(settings) as service,
        ):
            if isinstance(command, PlanRun):
                return await service.plan(command)
            return await service.export(command)

    _run_managed(run)


@embeddings.command(
    "embed", help="Submit one Batch job for the selected shards with inputs and no vectors."
)
@_run_options
@click.option("--shards", required=True, help=SHARDS_HELP)
@click.option(
    "--image-digest", help="The pipelines-gpu digest; needed once, for the run's first job."
)
@click.option("--max-tasks", required=True, help="Refuse a job of more shards than this.")
@click.option(
    "--max-vm-hours",
    required=True,
    help="Refuse a job whose tasks could use more VM-hours, every attempt to its limit.",
)
@click.option(
    "--parallelism", type=click.IntRange(1, 64), help="Tasks at once; OKP_EMBED_BATCH_PARALLELISM."
)
def embed_shards(
    run_id: str,
    bucket: str,
    shards: str,
    image_digest: str | None,
    max_tasks: str,
    max_vm_hours: str,
    parallelism: int | None,
) -> None:
    command = _command(
        EmbedShards,
        RUN_RULES,
        run=run_id,
        bucket=bucket,
        shards=shards,
        image_digest=image_digest,
        max_tasks=max_tasks,
        max_vm_hours=max_vm_hours,
    )
    settings = _settings(EmbedBatchSettings)

    async def run() -> BaseModel:
        async with bootstrap.open_embed_submission(settings, parallelism) as service:
            return await service.embed(command)

    _run(run)


@embeddings.command("embed-shard", help="Embed one shard on this machine's GPU, without Prefect.")
@_run_options
@click.option(
    "--shard", help="The shard; Batch tasks take theirs from OKP_SHARDS and BATCH_TASK_INDEX."
)
def embed_shard(run_id: str, bucket: str, shard: str | None) -> None:
    worker = _embed_worker()
    if shard is None and worker is None:
        raise click.UsageError("give --shard, or run as a Batch task of okp embeddings embed")
    chosen = shard if shard is not None else worker
    command = _command(EmbedShard, RUN_RULES, run=run_id, bucket=bucket, shard=chosen)
    settings = _settings(CommonSettings)
    attempt = int(os.environ.get("BATCH_TASK_RETRY_ATTEMPT", "0") or 0)

    async def run() -> BaseModel:
        async with bootstrap.open_shard_embedding(settings, command.run, attempt) as service:
            return await service.embed_shard(command)

    _run(run, admission_required=shard is not None)


def _embed_worker() -> int | None:
    """This Batch task's shard, if it runs as one: its index into the job's OKP_SHARDS."""
    try:
        operation = os.environ["OKP_BATCH_OPERATION_ID"]
        index = int(os.environ["BATCH_TASK_INDEX"])
        shards = expand(os.environ["OKP_SHARDS"])
    except (KeyError, ValueError):
        return None
    try:
        valid = UUID(operation).hex == operation
    except ValueError:
        return None
    return shards[index] if valid and 0 <= index < len(shards) else None


@embeddings.command("report", help="Sum the selected shards' receipts into reports/<name>.")
@_run_options
@click.option("--shards", required=True, help=SHARDS_HELP)
@click.option("--name", required=True, help="The report's name, such as pilot.")
@click.option("--job", "jobs", multiple=True, help="A Batch job name to include; repeatable.")
def report_run(run_id: str, bucket: str, shards: str, name: str, jobs: tuple[str, ...]) -> None:
    command = _command(
        ReportRun, RUN_RULES, run=run_id, bucket=bucket, shards=shards, name=name, jobs=jobs
    )
    settings = _settings(EmbedBatchSettings)

    async def run() -> BaseModel:
        async with bootstrap.open_run_report(settings) as service:
            return await service.report(command)

    _run(run)


@embeddings.command(
    "validate", help="Check the selected shards' vectors; writes reports/validation-<name>.json."
)
@_run_options
@click.option("--shards", required=True, help=SHARDS_HELP)
@click.option("--name", required=True, help="The validation's name, such as pilot or all.")
def validate_run(run_id: str, bucket: str, shards: str, name: str) -> None:
    command = _command(ValidateRun, RUN_RULES, run=run_id, bucket=bucket, shards=shards, name=name)
    settings = _settings(CommonSettings)

    async def run() -> BaseModel:
        async with bootstrap.open_run_validation(settings) as service:
            return await service.validate(command)

    _run(run)


@embeddings.command(
    "load-vectors",
    help=(
        "Load the selected shards' int8 vectors into ClickHouse for lookups by corpus ID. "
        "Rerun it to resume."
    ),
)
@_run_options
@click.option("--shards", required=True, help=SHARDS_HELP)
@click.option(
    "--validation",
    default="all",
    show_default=True,
    help="The name of a validation of every shard, which must have passed.",
)
@click.option(
    "--max-disk-share",
    type=click.FloatRange(0, MAX_DISK_SHARE, min_open=True),
    default=MAX_DISK_SHARE,
    show_default=True,
    help="Refuse to fill ClickHouse's disk beyond this share.",
)
@click.option(
    "--dry-run", is_flag=True, help="Report what would be loaded or refused; write nothing."
)
def load_vectors(run_id: str, bucket: str, dry_run: bool, **options: object) -> None:
    command = _command(
        LoadVectors, RUN_RULES, run=run_id, bucket=bucket, dry_run=dry_run, **options
    )
    settings = _settings(VectorLoadSettings)
    # A full load takes hours and can wait half an hour for disk space; show that on stderr.
    logging.basicConfig(format="%(asctime)s %(levelname)s %(name)s %(message)s")
    logging.getLogger("openknowledge_core.embedding_runs").setLevel(logging.INFO)

    async def run() -> BaseModel:
        async with bootstrap.open_vector_load(settings, command.run) as service:
            return await service.load(command)

    if dry_run:
        _run(run, admission_required=False)
    else:
        _run_load(run)


@embeddings.command(
    "cleanup-inputs",
    help="Delete the exported text, keeping receipts, once a validation of every shard passed.",
)
@_run_options
@click.option("--validation", default="all", show_default=True, help="The validation's name.")
def cleanup_inputs(run_id: str, bucket: str, validation: str) -> None:
    command = _command(CleanupInputs, RUN_RULES, run=run_id, bucket=bucket, validation=validation)
    settings = _settings(CommonSettings)

    async def run() -> BaseModel:
        async with bootstrap.open_input_cleanup(settings) as service:
            return await service.cleanup(command)

    _run(run)


@main.group()
def duplicates() -> None:
    """Duplicate detection over exported corpus Parquet tables."""


DETECT_RULES = {
    **OPTION_RULES,
    "export_id": "--export-id must be an 8-digit YYYYMMDD export id",
    "manifest_sha256": "--manifest-sha256 must be 64 hexadecimal digits",
    "rule_version": "--rule-version must be letters, digits, dots, hyphens or underscores",
    "output_tag": "--output-tag must be lowercase letters, digits and hyphens",
    "checkpoint_sha256": "--checkpoint-sha256 must be 64 hex digits",
    "max_papers_parts": "--max-papers-parts must be a whole number above 0",
    "threads": "--threads must be a whole number above 0",
    "stage_workers": "--stage-workers must be a whole number above 0",
    "image_digest": "--image-digest must look like sha256: followed by 64 hex digits",
}


@duplicates.command(
    "detect",
    help="Run DuckDB duplicate detection on a local staged export directory, without Prefect.",
)
@click.option(
    "--input-dir",
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    required=True,
    help="Local directory holding manifest.json and dataset Parquet subdirectories.",
)
@click.option(
    "--output-dir",
    type=click.Path(file_okay=False, path_type=Path),
    default=None,
    help="Output directory for Parquet tables, counts.json and blind samples.",
)
@click.option(
    "--check-sample",
    is_flag=True,
    default=False,
    help="Verify and score a bounded sample in memory with disk spill disabled; write no files.",
)
@click.option("--build-id", type=int, default=None, help="Assert manifest export_id (YYYYMMDD).")
@click.option(
    "--manifest-sha256",
    default=None,
    help="Pin manifest.json SHA-256 and verify every part's CRC32C.",
)
@click.option(
    "--rule-version",
    default=DEFAULT_RULE_VERSION,
    show_default=True,
    help="Rule version bound to samples and outputs.",
)
@click.option(
    "--prior-items",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    multiple=True,
    help="Prior blind items JSON to exclude from the hide sample (repeatable).",
)
@click.option(
    "--release-exclusions",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help="Release exclusions file; requires a new or empty --output-dir.",
)
@click.option("--memory-limit", default=None, help="Optional DuckDB memory_limit (e.g. '96GB').")
@click.option(
    "--python-memory-budget",
    default=None,
    help="Python working-set budget, capped at 90% of RAM minus DuckDB's limit.",
)
@click.option("--threads", type=int, default=None, help="Optional DuckDB thread count.")
@click.option(
    "--stage-workers",
    type=int,
    default=None,
    help="Parallel worker processes for paper staging and MinHash (default: auto).",
)
@click.option(
    "--temp-dir",
    type=click.Path(file_okay=False, path_type=Path),
    default=None,
    help="Scratch parent directory for DuckDB temp spill.",
)
@click.option(
    "--prev-groups",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help="Previous build paper_groups.parquet for sticky keep.",
)
@click.option(
    "--sample-seed",
    type=int,
    default=DEFAULT_SAMPLE_SEED,
    show_default=True,
    help="Seed for blind samples.",
)
@click.option(
    "--judgments",
    nargs=2,
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help="Two independent blind judge JSONL files (qid, label).",
)
@click.option(
    "--human-answers",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help="Blind human review answers JSONL (pid, label).",
)
@click.option(
    "--max-papers-parts",
    type=int,
    default=None,
    help="Subset test mode: read only the first N paper parts and overlapping companion parts.",
)
@click.option(
    "--checkpoint-dir",
    type=click.Path(file_okay=False, path_type=Path),
    help="Save full-run review inputs in a new private directory. Requires a manifest pin.",
)
@click.option(
    "--checkpoint-sha256", help="Replay from --checkpoint-dir with this trusted receipt SHA-256."
)
def duplicates_detect(
    checkpoint_dir: Path | None,
    checkpoint_sha256: str | None,
    input_dir: Path,
    output_dir: Path | None,
    check_sample: bool,
    build_id: int | None,
    manifest_sha256: str | None,
    rule_version: str,
    prior_items: tuple[Path, ...],
    release_exclusions: Path | None,
    memory_limit: str | None,
    python_memory_budget: str | None,
    threads: int | None,
    stage_workers: int | None,
    temp_dir: Path | None,
    prev_groups: Path | None,
    sample_seed: int,
    judgments: tuple[Path, Path] | None,
    human_answers: Path | None,
    max_papers_parts: int | None,
) -> None:
    command = _command(
        DetectDuplicates,
        DETECT_RULES,
        checkpoint_dir=checkpoint_dir,
        checkpoint_sha256=checkpoint_sha256,
        input_dir=input_dir,
        output_dir=output_dir,
        check_sample=check_sample,
        build_id=build_id,
        manifest_sha256=manifest_sha256,
        rule_version=rule_version,
        prior_items=prior_items,
        release_exclusions=release_exclusions,
        memory_limit=memory_limit,
        python_memory_budget=python_memory_budget,
        threads=threads,
        stage_workers=stage_workers,
        temp_dir=temp_dir,
        prev_groups=prev_groups,
        sample_seed=sample_seed,
        judgments=judgments,
        human_answers=human_answers,
        max_papers_parts=max_papers_parts,
    )
    detector = bootstrap.open_duplicate_detector()
    _run(lambda: detector.detect(command.to_options()), admission_required=False)


@duplicates.command(
    "detect-batch",
    help=(
        "Batch worker command: read duplicates/input/<export-id>/ from GCS, run DuckDB "
        "detection, and upload outputs to duplicates/output/<export-id>/."
    ),
)
@click.option("--export-id", required=True, help="YYYYMMDD export id under duplicates/input/.")
@click.option(
    "--bucket",
    required=True,
    envvar="OKP_DUPLICATES_BUCKET",
    help="Curated bucket holding duplicates/input/ and duplicates/output/.",
)
@click.option(
    "--rule-version",
    default=DEFAULT_RULE_VERSION,
    show_default=True,
    help="Rule version bound to samples and outputs.",
)
@click.option(
    "--sample-seed",
    type=int,
    default=DEFAULT_SAMPLE_SEED,
    show_default=True,
    help="Seed for blind samples.",
)
@click.option(
    "--manifest-sha256",
    default=None,
    help="Optional SHA-256 pin for duplicates/input/<export-id>/manifest.json.",
)
@click.option(
    "--max-papers-parts",
    type=int,
    default=None,
    help="Subset test mode: download and score only the first N paper parts.",
)
@click.option(
    "--sample-only",
    is_flag=True,
    default=False,
    help="Run bounded in-memory check-sample mode and upload only counts.json telemetry.",
)
@click.option(
    "--output-tag",
    default=None,
    help="Optional sub-folder under duplicates/output/<export-id>/ (e.g. subset-2parts).",
)
@click.option("--memory-limit", default=None, help="Optional DuckDB memory_limit (e.g. '96GB').")
@click.option("--python-memory-budget", default=None, help="Optional Python working-set budget.")
@click.option("--threads", type=int, default=None, help="Optional DuckDB thread count.")
@click.option(
    "--stage-workers",
    type=int,
    default=None,
    help="Parallel worker processes for paper staging and MinHash (default: auto).",
)
@click.option(
    "--work-dir",
    type=click.Path(file_okay=False, path_type=Path),
    default=None,
    help="Parent directory on the scratch disk for downloaded inputs and local outputs.",
)
@click.option(
    "--temp-dir",
    type=click.Path(file_okay=False, path_type=Path),
    default=None,
    help="Scratch parent directory for DuckDB temp spill.",
)
def duplicates_detect_batch(
    export_id: str,
    bucket: str,
    rule_version: str,
    sample_seed: int,
    manifest_sha256: str | None,
    max_papers_parts: int | None,
    sample_only: bool,
    output_tag: str | None,
    memory_limit: str | None,
    python_memory_budget: str | None,
    threads: int | None,
    stage_workers: int | None,
    work_dir: Path | None,
    temp_dir: Path | None,
) -> None:
    command = _command(
        DetectBatch,
        DETECT_RULES,
        export_id=export_id,
        bucket=bucket,
        rule_version=rule_version,
        sample_seed=sample_seed,
        manifest_sha256=manifest_sha256,
        max_papers_parts=max_papers_parts,
        sample_only=sample_only,
        output_tag=output_tag,
        memory_limit=memory_limit,
        python_memory_budget=python_memory_budget,
        threads=threads,
        stage_workers=stage_workers,
        work_dir=work_dir,
        temp_dir=temp_dir,
    )
    settings = _settings(CommonSettings)
    # Batch sends stderr to Cloud Logging, a second record beside progress.json in the bucket.
    logging.basicConfig(format="%(asctime)s %(levelname)s %(name)s %(message)s")
    logging.getLogger("openknowledge_core.duplicates").setLevel(logging.INFO)

    async def run() -> BaseModel:
        async with bootstrap.open_duplicate_batch_detection(settings) as service:
            return await service.run(command)

    _run(run, admission_required=not _detect_batch_worker())


def _detect_batch_worker() -> bool:
    try:
        operation = os.environ["OKP_BATCH_OPERATION_ID"]
        index = int(os.environ["BATCH_TASK_INDEX"])
        return UUID(operation).hex == operation and index >= 0
    except (KeyError, ValueError):
        return False


@duplicates.command(
    "detect-spec",
    help="Print the Cloud Batch job id and spec JSON for duplicate detection without submitting.",
)
@click.option("--export-id", required=True, help="YYYYMMDD export id under duplicates/input/.")
@click.option(
    "--bucket",
    required=True,
    envvar="OKP_DUPLICATES_BUCKET",
    help="Curated bucket holding duplicates/input/ and duplicates/output/.",
)
@click.option("--image-digest", required=True, help="Pinned pipelines image sha256 digest.")
@click.option("--rule-version", default=DEFAULT_RULE_VERSION, show_default=True)
@click.option("--sample-seed", type=int, default=DEFAULT_SAMPLE_SEED, show_default=True)
@click.option("--manifest-sha256", default=None)
@click.option("--max-papers-parts", type=int, default=None)
@click.option("--sample-only", is_flag=True, default=False)
@click.option("--output-tag", default=None)
@click.option("--memory-limit", default=None)
@click.option("--python-memory-budget", default=None)
@click.option("--threads", type=int, default=None)
@click.option("--stage-workers", type=int, default=None)
def duplicates_detect_spec(
    export_id: str,
    bucket: str,
    image_digest: str,
    rule_version: str,
    sample_seed: int,
    manifest_sha256: str | None,
    max_papers_parts: int | None,
    sample_only: bool,
    output_tag: str | None,
    memory_limit: str | None,
    python_memory_budget: str | None,
    threads: int | None,
    stage_workers: int | None,
) -> None:
    job = _command(
        DetectJob,
        DETECT_RULES,
        export_id=export_id,
        bucket=bucket,
        image_digest=image_digest,
        rule_version=rule_version,
        sample_seed=sample_seed,
        manifest_sha256=manifest_sha256,
        max_papers_parts=max_papers_parts,
        sample_only=sample_only,
        output_tag=output_tag,
        memory_limit=memory_limit,
        python_memory_budget=python_memory_budget,
        threads=threads,
        stage_workers=stage_workers,
    )
    settings = _settings(DetectBatchSettings)
    job_id, spec = bootstrap.build_detect_spec(settings, job)
    click.echo(json.dumps({"job_id": job_id, "spec": spec}, indent=2))


@duplicates.command(
    "publish",
    help=(
        "Audit-gated ClickHouse publication for duplicate tables. Defaults to --dry-run; "
        "pass --apply to stage, verify, materialize projections, and EXCHANGE TABLES."
    ),
)
@click.option(
    "--source-dir",
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    required=True,
    help="Directory holding counts.json, paper_groups/links/flags Parquet files, and gate report.",
)
@click.option(
    "--gate-report",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help="Path to audited gate_report.json (defaults to <source-dir>/gate_report.json).",
)
@click.option(
    "--final-audit-answers",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help=(
        "Path to Stage 2 independent human audit answers JSONL "
        "(defaults to <source-dir>/final_answers.jsonl)."
    ),
)
@click.option(
    "--export-id",
    default=None,
    help="Optional YYYYMMDD export id asserted to match gate_report.json and counts.json.",
)
@click.option(
    "--apply/--dry-run",
    "apply_changes",
    default=False,
    show_default=True,
    help="Execute ClickHouse staging load and atomic swap; default is --dry-run.",
)
def duplicates_publish(
    source_dir: Path,
    gate_report: Path | None,
    final_audit_answers: Path | None,
    export_id: str | None,
    apply_changes: bool,
) -> None:
    command = _command(
        PublishDuplicates,
        DETECT_RULES,
        source_dir=source_dir,
        gate_report=gate_report,
        final_audit_answers=final_audit_answers,
        export_id=export_id,
        dry_run=not apply_changes,
    )
    if command.dry_run:
        service = bootstrap.open_duplicate_publish_dry_run()
        _run(lambda: service.publish(command), admission_required=False)
        return

    settings = _settings(DuplicatesPublishSettings)

    async def run() -> BaseModel:
        async with bootstrap.open_duplicate_publish(settings) as service:
            return await service.publish(command)

    _run_load(run)


@main.group("admission")
def admission_cli() -> None:
    """Deployment admission; opening requires the deployment owner's verified recovery."""


def _admission_action(action: Literal["status", "close", "open"], slots: int = 0) -> None:
    from openknowledge_pipelines import admission

    try:
        current = admission.release(slots) if slots else admission.status(action)
        click.echo(current.model_dump_json())
    except admission.AdmissionError as exc:
        raise click.ClickException(str(exc)) from None
    except Exception:
        raise click.ClickException(
            "Admission unavailable or invalid; state may be uncertain; "
            "inspect status before retrying"
        ) from None


@admission_cli.command("status")
def admission_status() -> None:
    _admission_action("status")


@admission_cli.command("close")
def admission_close() -> None:
    _admission_action("close")


@admission_cli.command("open")
def admission_open() -> None:
    _admission_action("open")


@admission_cli.command(
    "release",
    help="Free all held slots while closed, once their runs and external work are gone.",
)
@click.option(
    "--slots",
    type=click.IntRange(min=1),
    required=True,
    help="The slots status reports as held.",
)
def admission_release(slots: int) -> None:
    _admission_action("status", slots)


@main.group()
def search() -> None:
    """The paper search index."""


@search.command("index", help="Queue the papers indexing deployment and wait for its final state.")
def index() -> None:
    from prefect.client.schemas.objects import FlowRun
    from prefect.deployments import run_deployment
    from prefect.exceptions import ObjectNotFound

    from openknowledge_pipelines import admission
    from openknowledge_pipelines.index_deployment import DEPLOYMENT_NAME

    _require_managed_server((admission.NAME,))
    try:
        run = cast("FlowRun", run_deployment(DEPLOYMENT_NAME))
    except ObjectNotFound:
        raise click.ClickException(
            f"{DEPLOYMENT_NAME} is not served yet; run okp serve-index on the OpenSearch VM"
        ) from None
    message = f"Flow run {run.name} ({run.id}): {run.state or 'unknown state'}"
    if run.state is None or not run.state.is_completed():
        raise click.ClickException(message)
    click.echo(message)


@main.command("serve-index", help="Serve only search indexing on the OpenSearch VM.")
def serve_index() -> None:
    from openknowledge_pipelines.index_deployment import serve

    _settings(SearchSettings)
    serve()


@main.group()
def vector() -> None:
    """Immutable vector generation indexing and Qdrant lifecycle commands."""


@vector.command(
    "export-metadata",
    help="Export live papers metadata for one corpus ID shard range to Parquet.",
)
@click.option("--shard", type=click.IntRange(min=0), required=True)
@click.option("--shard-width", type=click.IntRange(min=1), default=100_000, show_default=True)
@click.option(
    "--output",
    "output_path",
    type=click.Path(dir_okay=False, path_type=Path),
    required=True,
)
@click.option(
    "--include-live-abstract",
    is_flag=True,
    help="Join paper_abstract_best (with shared-work exclusion) for live has_abstract.",
)
def vector_export_metadata(
    shard: int, shard_width: int, output_path: Path, include_live_abstract: bool
) -> None:
    from openknowledge_pipelines import admission, deployments

    settings = _settings(VectorExportSettings)
    _require_managed_server((deployments.LOAD_LIMIT,))
    low = shard * shard_width
    high = (shard + 1) * shard_width - 1

    class _Exported(BaseModel):
        shard: int
        low: int
        high: int
        output: str

    async def run() -> BaseModel:
        async with (
            deployments.one_clickhouse_reader(),
            admission.execution(release_on_exception=True, release_on_cancel=True),
            bootstrap.open_vector_metadata_exporter(settings) as exporter,
        ):
            await exporter.export_metadata(
                low=low,
                high=high,
                file=output_path,
                include_live_abstract=include_live_abstract,
            )
        return _Exported(shard=shard, low=low, high=high, output=str(output_path))

    _run_managed(run)


@vector.command(
    "load-shard",
    help="Cloud Batch worker: load one pinned GCS fp16 shard using the generation plan.json.",
)
@click.option("--collection", required=True)
@click.option("--generation-id", required=True)
@click.option("--run", "embedding_run", required=True)
@click.option("--bucket", "curated_bucket", required=True)
@click.option("--artifacts-prefix", default="vectors/generations", show_default=True)
@click.option("--shard", type=click.IntRange(min=0), default=None)
@click.option("--expected-vectors-generation", type=click.IntRange(min=1), default=None)
@click.option("--corpus-mean-sha256", default=None)
def vector_load_shard(
    collection: str,
    generation_id: str,
    embedding_run: str,
    curated_bucket: str,
    artifacts_prefix: str,
    shard: int | None,
    expected_vectors_generation: int | None,
    corpus_mean_sha256: str | None,
) -> None:
    from openknowledge_core.vectors import LoadVectorShard

    selected_shard = shard if shard is not None else _embed_worker()
    if selected_shard is None:
        raise click.UsageError(
            "pass --shard or use a Batch task with OKP_SHARDS and BATCH_TASK_INDEX"
        )

    command = _command(
        LoadVectorShard,
        {},
        collection=collection,
        generation_id=generation_id,
        embedding_run=embedding_run,
        curated_bucket=curated_bucket,
        artifacts_prefix=artifacts_prefix,
        shard=selected_shard,
        expected_vectors_generation=expected_vectors_generation,
        corpus_mean_sha256=corpus_mean_sha256,
    )
    settings = _settings(QdrantVectorSettings)

    async def run() -> BaseModel:
        async with bootstrap.open_vector_shard_service(settings) as service:
            return await service.load_shard(command)

    if shard is None:
        _run(run, admission_required=False)
        return
    from openknowledge_pipelines import deployments

    _require_managed_server((deployments.QDRANT_LIMIT,))

    async def guarded() -> BaseModel:
        async with deployments.one_qdrant_writer():
            return await run()

    _run_managed(guarded)


@vector.command("submit", help="Plan, prepare Qdrant, and submit a Cloud Batch vector load job.")
@click.option(
    "--only-shard",
    type=click.IntRange(min=0),
    help="Load just this input shard for a preflight check.",
)
def vector_submit(only_shard: int | None) -> None:
    from openknowledge_pipelines import deployments

    _require_managed_server((deployments.QDRANT_LIMIT, deployments.LOAD_LIMIT))
    _settings(VectorBatchSettings)
    _run_managed(lambda: deployments.vector_index_submit(only_shard=only_shard))


@vector.command(
    "finalize",
    help="Finalize a loaded Qdrant collection outside admission, then verify and publish alias.",
)
@click.option("--collection", required=True)
@click.option("--expected-points", type=click.IntRange(min=0), default=None)
@click.option("--take-snapshot", is_flag=True)
def vector_finalize(collection: str, expected_points: int | None, take_snapshot: bool) -> None:
    from openknowledge_pipelines import deployments

    _require_managed_server((deployments.QDRANT_LIMIT,))
    _settings(VectorBatchSettings)
    _run_managed(
        lambda: deployments.vector_index_reconcile(
            collection=collection,
            expected_points=expected_points,
            take_snapshot=take_snapshot,
        )
    )


@vector.command("inspect", help="Inspect a Qdrant collection's health, exact counts, and alias.")
@click.option("--collection", required=True)
def vector_inspect(collection: str) -> None:
    settings = _settings(VectorIndexSettings)

    async def run() -> BaseModel:
        async with bootstrap.open_vector_service(settings) as (service, _):
            found = await service.inspect(collection)
            if found is None:
                raise click.ClickException(f"Qdrant collection {collection!r} does not exist")
            return found

    _run(run, admission_required=False)


@vector.command("snapshot", help="Create a backend snapshot of a Qdrant collection.")
@click.option("--collection", required=True)
def vector_snapshot(collection: str) -> None:
    from openknowledge_core.vectors import SnapshotVectorGeneration

    command = _command(SnapshotVectorGeneration, {}, collection=collection)
    settings = _settings(VectorIndexSettings)

    from openknowledge_pipelines import deployments

    _require_managed_server((deployments.QDRANT_LIMIT,))

    async def run() -> BaseModel:
        async with (
            deployments.one_qdrant_writer(),
            bootstrap.open_vector_service(settings) as (service, _),
        ):
            return await service.snapshot(command)

    _run_managed(run)


@main.command(help=SERVE_HELP, short_help=SERVE_HELP)
def serve() -> None:
    _settings(BatchSettings)
    _settings(WatchdogSettings)
    from openknowledge_pipelines import deployments

    deployments.serve()


def _command[C: BaseModel](kind: type[C], rules: Mapping[str, str], **values: object) -> C:
    try:
        return kind.model_validate(values)
    except ValidationError as exc:
        errors = exc.errors(include_input=False, include_url=False)
        options = dict.fromkeys(str(error["loc"][0]) for error in errors if error["loc"])
        together = [
            error["msg"].removeprefix("Value error, ") for error in errors if not error["loc"]
        ]
    messages = [rules.get(option, f"--{option} is not valid") for option in options]
    raise click.UsageError("; ".join(messages + together) or "these options do not fit together")


def _settings[S: CommonSettings](kind: type[S]) -> S:
    try:
        return kind()  # pyright: ignore[reportCallIssue]  # fields come from the environment
    except ValidationError as exc:
        problems = [_setting_problem(error) for error in exc.errors(include_input=False)]
    raise click.ClickException("; ".join(problems))


def _setting_problem(error: Any) -> str:  # noqa: ANN401 - pydantic's ErrorDetails
    field = ".".join(str(part) for part in error["loc"])
    if not field:
        return str(error["msg"]).removeprefix("Value error, ")
    prefix = PipelineSettings.model_config.get("env_prefix", "")
    name = field if field.isupper() else f"{prefix}{field}".upper()
    if error["type"] == "missing":
        return MISSING_KEY if name == "S2_API_KEY" else f"{name} is not set"
    return SETTING_RULES.get(name, f"{name}: {str(error['msg']).removeprefix('Value error, ')}")


def _run_load(run: Callable[[], Coroutine[Any, Any, BaseModel]]) -> None:
    from openknowledge_pipelines import admission, deployments

    _require_managed_server((deployments.LOAD_LIMIT,))

    async def guarded() -> BaseModel:
        async with deployments.one_clickhouse_loader(wait=False), admission.execution():
            return await run()

    _run_managed(guarded)


def _run(
    run: Callable[[], Coroutine[Any, Any, BaseModel]], *, admission_required: bool = True
) -> None:
    async def guarded() -> BaseModel:
        if not admission_required:
            return await run()
        from openknowledge_pipelines import admission

        try:
            async with admission.execution():
                return await run()
        except admission.AdmissionError as exc:
            raise click.ClickException(str(exc)) from None

    try:
        result = asyncio.run(guarded())
    except IngestionError as exc:
        message = str(exc)
    else:
        click.echo(result.model_dump_json())
        return
    raise click.ClickException(message)


@s2.command("read-base", help="Stream a bounded JSONL prefix of a completed raw base with lineage.")
@click.option("--dataset", type=click.Choice(["s2orc_v2", "embeddings-specter_v2"]), required=True)
@click.option("--release", required=True)
@click.option("--bucket", required=True)
@click.option("--prefix", default="semantic-scholar", show_default=True)
@click.option("--max-records", type=click.IntRange(1, 10000), default=10, show_default=True)
@click.option("--max-record-bytes", type=click.IntRange(1, 67108864), default=8388608)
def read_base(
    dataset: str,
    release: str,
    bucket: str,
    prefix: str,
    max_records: int,
    max_record_bytes: int,
) -> None:
    from openknowledge_core.ingestion.consumers import ConsumeBase

    command = _command(
        ConsumeBase,
        OPTION_RULES,
        dataset=dataset,
        release=release,
        bucket=bucket,
        prefix=prefix,
        max_records=max_records,
        max_record_bytes=max_record_bytes,
    )
    settings = _settings(CommonSettings)

    async def run() -> None:
        async with bootstrap.open_archive_consumer(settings) as consumer:
            async with aclosing(consumer.stream(command)) as records:
                async for record in records:
                    click.echo(record.model_dump_json())

    try:
        asyncio.run(run())
    except IngestionError as exc:
        raise click.ClickException(str(exc)) from None


@main.group("citation-intent", help="Score citation mentions with a packaged intent classifier.")
def citation_intent() -> None:
    pass


@citation_intent.command(
    "score",
    help="Score a Parquet or JSONL file of citation mentions with a verified model package.",
)
@click.option(
    "--package",
    "package_dir",
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    required=True,
)
@click.option(
    "--input",
    "input_path",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    required=True,
)
@click.option(
    "--output",
    "output_path",
    type=click.Path(dir_okay=False, path_type=Path),
    required=True,
)
@click.option(
    "--device",
    type=click.Choice(["auto", "cpu", "mps", "cuda"]),
    default="auto",
    show_default=True,
)
@click.option("--batch-size", type=click.IntRange(1, 1024), default=32, show_default=True)
@click.option(
    "--allow-unapproved",
    is_flag=True,
    help="Also accept a package that is not on the approved list, such as a candidate model.",
)
def score_citation_intent(
    package_dir: Path,
    input_path: Path,
    output_path: Path,
    device: Literal["auto", "cpu", "mps", "cuda"],
    batch_size: int,
    allow_unapproved: bool,
) -> None:
    from openknowledge_core.citation_intent import (
        ScoreCitationIntentFile,
        ScoreCitationIntentResult,
        check_output_writable,
        file_kind,
        read_mentions_file,
        write_scores_file,
    )

    try:
        command = ScoreCitationIntentFile(
            package_dir=package_dir,
            input_path=input_path,
            output_path=output_path,
            device=device,
            batch_size=batch_size,
            allow_unapproved=allow_unapproved,
        )
        settings = CitationIntentSettings(
            citation_intent_device=command.device,
            citation_intent_batch_size=command.batch_size,
            citation_intent_allow_unapproved=command.allow_unapproved,
        )
        file_kind(command.output_path)
        check_output_writable(command.output_path)
        mentions = read_mentions_file(command.input_path)
    except (ValueError, OSError) as exc:
        raise click.ClickException(str(exc)) from None

    async def run() -> ScoreCitationIntentResult:
        async with bootstrap.open_citation_intent_scorer(settings, command.package_dir) as service:
            scores, summary = await service.score_mentions(mentions)
            roles = await service.package_roles()
            write_scores_file(command.output_path, scores, roles)
            return ScoreCitationIntentResult.from_summary(command.output_path, summary)

    try:
        result = asyncio.run(run())
    except (IngestionError, ValueError, OSError) as exc:
        raise click.ClickException(str(exc)) from None
    click.echo(result.model_dump_json())
