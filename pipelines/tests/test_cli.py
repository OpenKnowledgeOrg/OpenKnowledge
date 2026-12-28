import asyncio
import json
import logging
import os
import socket
import subprocess
import sys
from collections.abc import AsyncGenerator, Awaitable
from contextlib import asynccontextmanager
from datetime import timedelta
from pathlib import Path
from typing import cast

import pytest
from click.testing import CliRunner
from prefect.client.orchestration import get_client
from prefect.client.schemas.actions import DeploymentScheduleCreate, GlobalConcurrencyLimitUpdate
from prefect.client.schemas.objects import State
from prefect.client.schemas.schedules import CronSchedule
from prefect.context import use_profile
from prefect.deployments.runner import RunnerDeployment
from prefect.flows import load_flow_from_entrypoint
from prefect.settings import PREFECT_API_URL, Profile, temporary_settings

from openknowledge_adapters import batch, clickhouse, gcs
from openknowledge_adapters.batch.jobs import job_spec
from openknowledge_contracts.manifests import ObjectPath, ShardReceipt
from openknowledge_contracts.sources import SOURCES
from openknowledge_core.embedding_runs.commands import ExportResult
from openknowledge_core.ingestion import (
    DownloadDataset,
    DownloadDatasetService,
    DownloadDiff,
    LoadDatasetService,
    ShardJob,
    WatchdogResult,
    WatchdogService,
)
from openknowledge_core.ingestion.read_tables import BuildReadTablesResult
from openknowledge_pipelines import admission, bootstrap, cli, deployments
from openknowledge_pipelines.flows.s2_download import s2_download_flow
from openknowledge_pipelines.settings import (
    LoadSettings,
    PipelineSettings,
    WatchdogSettings,
)
from tests.fakes.ports import (
    PAPERS,
    PRODUCER,
    RELEASE,
    FakeApplied,
    FakeJobs,
    FakeSource,
    FakeStore,
    FakeTables,
    applied_release,
    clock,
)

ROOT = Path(__file__).resolve().parents[2]
TARGET = ["--bucket", "raw", "--prefix", "s2"]
LOAD_ENV = {
    "OKP_CLICKHOUSE_URL": "http://clickhouse:8123",
    "CLICKHOUSE_PASSWORD": "dev",
    "OKP_CLICKHOUSE_RAW_BUCKET": "raw",
}
SEARCH_ENV = {
    "OKP_OPENSEARCH_URL": "http://opensearch:9200",
    "OPENSEARCH_PASSWORD": "dev",
    "OKP_INDEX_SHARDS": "2",
}
BATCH_ENV = {
    "S2_API_KEY": "k",
    "OKP_IMAGE_DIGEST": "sha256:" + "a" * 64,
    "OKP_BATCH_PROJECT": "p",
    "OKP_BATCH_REGION": "europe-west4",
    "OKP_BATCH_SERVICE_ACCOUNT": "download@p.iam.gserviceaccount.com",
    "OKP_BATCH_NETWORK": "n",
    "OKP_BATCH_SUBNETWORK": "s",
    "OKP_BATCH_IMAGE_REPOSITORY": "repo/pipelines",
    "OKP_BATCH_S2_KEY_SECRET": "projects/p/secrets/s2-api-key/versions/latest",
}


def okp(*args: str) -> tuple[int, str]:
    result = CliRunner().invoke(cli.main, ["s2", *args])
    return result.exit_code, result.output


def okp_oa(*args: str, env: dict[str, str] | None = None) -> tuple[int, str]:
    result = CliRunner().invoke(cli.main, ["openalex", *args], env=env)
    return result.exit_code, result.output


@pytest.mark.usefixtures("wired")
def test_pin_prints_the_explicit_release() -> None:
    code, output = okp("pin", *TARGET)
    assert code == 0, output
    assert json.loads(output) == {
        "release_id": "2026-10-06",
        "record": {"bucket": "raw", "name": "s2/2026-10-06/release.json"},
    }


@pytest.mark.usefixtures("wired", "prefect_server")
def test_download_runs_the_flow_and_prints_the_result(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in BATCH_ENV:
        if key != "S2_API_KEY":
            monkeypatch.delenv(key, raising=False)
    code, output = okp("download", "--release", "2026-10-06", "--dataset", "papers", *TARGET)
    assert code == 0, output
    result = json.loads(output.splitlines()[-1])
    assert list(result) == [
        "release_id",
        "dataset",
        "shards",
        "created",
        "recovered",
        "verified",
        "inventory",
        "manifest",
    ]
    assert (result["shards"], result["created"]) == (2, 2)


@pytest.mark.usefixtures("wired")
def test_download_shard_archives_one_shard(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OKP_SHARD", "1")
    code, output = okp("download-shard", "--release", "2026-10-06", "--dataset", "papers", *TARGET)
    assert code == 0, output
    result = json.loads(output)
    assert (result["index"], result["outcome"]) == (1, "created")
    assert result["receipt"]["name"] == "s2/2026-10-06/papers/part-1.gz.receipt.json"


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (["download", "--dataset", "papers", *TARGET], "Missing option '--release'"),
        (
            ["download", "--release", "latest", "--dataset", "papers", *TARGET],
            "--release must look like 2026-10-06",
        ),
        (
            ["download", "--release", "2026-10-06", "--dataset", "Papers", *TARGET],
            "--dataset must look like publication-venues",
        ),
        (
            ["download-shard", "--release", "2026-10-06", "--dataset", "papers", *TARGET],
            "Missing option '--shard'",
        ),
        (["pin", "--bucket", "Raw"], "--bucket must be a bucket name"),
        (["pin", "--bucket", "raw", "--prefix", "a//b"], "--prefix must look like"),
        (
            ["download-shard", "--release", "2026-10-06", "--dataset", "papers", "--shard", "-1"]
            + TARGET,
            "--shard must be a whole number like 0",
        ),
        (
            ["download-shard", "--release", "2026-10-06", "--dataset", "papers", "--shard", "x"]
            + TARGET,
            "--shard must be a whole number like 0",
        ),
        (
            ["download-shard", "--release", "2026-10-06", "--dataset", "papers", "--shard", "0"]
            + ["--part", "updates", *TARGET],
            "a diff file needs both the release it starts from and its part",
        ),
    ],
)
@pytest.mark.usefixtures("wired")
def test_bad_options_exit_2(args: list[str], message: str) -> None:
    code, output = okp(*args)
    assert code == 2
    assert message in output


@pytest.mark.usefixtures("prefect_server")
def test_load_runs_the_flow_without_an_s2_key(
    monkeypatch: pytest.MonkeyPatch, wired: DownloadDatasetService, store: FakeStore
) -> None:
    deployments.ensure_limits()
    assert okp("download", "--release", "2026-10-06", "--dataset", "papers", *TARGET)[0] == 0

    @asynccontextmanager
    async def open_load_service(settings: LoadSettings) -> AsyncGenerator[LoadDatasetService]:
        yield LoadDatasetService(
            store=store,
            tables=FakeTables(store),
            applied=FakeApplied(),
            producer=PRODUCER,
            clock=clock,
        )

    monkeypatch.setattr(bootstrap, "open_load_service", open_load_service)
    monkeypatch.delenv("S2_API_KEY")
    for name, value in LOAD_ENV.items():
        monkeypatch.setenv(name, value)
    code, output = okp("load", "--release", "2026-10-06", "--dataset", "papers", *TARGET)
    assert code == 0, output
    assert json.loads(output.splitlines()[-1])["loaded"] == 2


@pytest.mark.usefixtures("prefect_server")
def test_serve_offers_the_load_flow_by_module_path(monkeypatch: pytest.MonkeyPatch) -> None:
    served: list[RunnerDeployment] = []

    def fake_serve(*found: RunnerDeployment, limit: int) -> None:
        assert limit == 3
        served.extend(found)

    monkeypatch.setattr(deployments, "prefect_serve", fake_serve)
    for name, value in {**LOAD_ENV, **BATCH_ENV}.items():
        monkeypatch.setenv(name, value)
    result = CliRunner().invoke(cli.main, ["serve"])
    assert result.exit_code == 0, result.output
    assert [load_flow_from_entrypoint(str(found.entrypoint)) for found in served] == [
        deployments.s2_sync,
        deployments.s2_load,
        deployments.s2_load_diff,
        deployments.s2_build_read_tables,
        deployments.duplicates_export,
        deployments.duplicates_detect,
        deployments.s2_batch_download,
        deployments.s2_batch_download_diff,
        deployments.s2_batch_download_fulltext,
        deployments.s2_batch_download_fulltext_diff,
        deployments.s2_batch_download_embeddings,
        deployments.s2_batch_download_embeddings_diff,
        deployments.openalex_batch_download,
        deployments.openalex_load,
        deployments.openalex_release_check,
        deployments.watchdog,
    ]
    assert [found.concurrency_limit for found in served] == [1] * 15 + [None]
    _coordinator, *unscheduled, check, watchdog = served
    assert [found.schedules for found in unscheduled] == [[]] * 13
    # Off until enabled: each new release downloads about 800 GB and reindexes every paper.
    [weekly] = cast("list[DeploymentScheduleCreate]", check.schedules)
    assert weekly.active is False
    [scheduled] = cast("list[DeploymentScheduleCreate]", watchdog.schedules)
    assert isinstance(scheduled.schedule, CronSchedule)
    # from_flow stores no timezone for a cron, and the server reads None as UTC.
    assert (scheduled.schedule.cron, scheduled.schedule.timezone, scheduled.active) == (
        "0 */6 * * *",
        None,
        True,
    )
    with get_client(sync_client=True) as client:
        for name in (deployments.S2_LIMIT, deployments.LOAD_LIMIT):
            assert client.read_global_concurrency_limit_by_name(name).limit == 1


@pytest.mark.usefixtures("prefect_server")
async def test_the_watchdog_deployment_runs_over_the_wired_service(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    fake = FakeApplied()
    fake.records.append(applied_release("papers", RELEASE, timedelta(days=4)))

    @asynccontextmanager
    async def open_watchdog(settings: WatchdogSettings) -> AsyncGenerator[WatchdogService]:
        yield WatchdogService(applied=fake, clock=clock)

    monkeypatch.setattr(bootstrap, "open_watchdog", open_watchdog)
    monkeypatch.delenv("S2_API_KEY", raising=False)
    for name, value in LOAD_ENV.items():
        monkeypatch.setenv(name, value)
    caplog.set_level(logging.INFO)
    # The watchdog only reads, so it keeps reporting while admission is closed.
    admission.status("close")
    try:
        # Flow is invariant in its return type, so pyright cannot pick the awaitable overload.
        state = await cast(
            "Awaitable[State[WatchdogResult]]", deployments.watchdog(return_state=True)
        )
    finally:
        # Other tests may leave a slot held, which open refuses; restore capacity directly.
        with get_client(sync_client=True) as client:
            client.update_global_concurrency_limit(
                admission.NAME, GlobalConcurrencyLimitUpdate(limit=admission.OPEN_LIMIT)
            )
    assert state.is_completed()
    result = await state.aresult()
    assert (result.stale, len(result.never_loaded)) == ((), 5)
    assert "watchdog checked 6 tables: 0 older than 14 days, 5 never loaded" in caplog.messages


def test_a_missing_key_fails_before_anything_opens(monkeypatch: pytest.MonkeyPatch) -> None:
    @asynccontextmanager
    async def must_not_open(settings: PipelineSettings) -> AsyncGenerator[DownloadDatasetService]:
        pytest.fail("no service may open without a key")
        yield  # pragma: no cover

    monkeypatch.delenv("S2_API_KEY", raising=False)
    monkeypatch.setattr(bootstrap, "open_service", must_not_open)
    code, output = okp("pin", *TARGET)
    assert code == 1
    assert "S2_API_KEY is not set" in output


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("OKP_S2_ATTEMPTS", "many-topsecret"),
        ("OKP_IMAGE_DIGEST", "sha256:topsecret"),
        ("S2_API_KEY", "topsecret\u00a0"),
    ],
)
@pytest.mark.usefixtures("wired")
def test_a_bad_setting_is_named_without_its_value(
    monkeypatch: pytest.MonkeyPatch, name: str, value: str
) -> None:
    monkeypatch.setenv(name, value)
    code, output = okp("pin", *TARGET)
    assert code == 1
    assert name in output and "topsecret" not in output and "Value error" not in output


@pytest.mark.usefixtures("wired")
def test_an_option_error_names_the_option_once_with_a_valid_value() -> None:
    code, output = okp("pin", "--release", "2026-1-6", *TARGET)
    assert code == 2
    assert output.count("--release") == 1
    assert "must be latest or look like 2026-10-06" in output and "pattern" not in output


def test_the_group_help_shows_every_summary_whole() -> None:
    result = CliRunner().invoke(cli.main, ["s2", "--help"], terminal_width=60)
    code, output = result.exit_code, result.output
    assert code == 0
    listed = " ".join(output.split("Commands:")[1].split())
    assert all(
        text in listed for text in (cli.PIN_HELP, cli.DOWNLOAD_HELP, cli.DOWNLOAD_SHARD_HELP)
    )


def test_an_ingestion_error_exits_1_with_its_message(
    wired: DownloadDatasetService, source: FakeSource
) -> None:
    source.files["papers"]["part-0.gz"] = PAPERS["part-0.gz"][:-4]
    code, output = okp(
        "download-shard", "--release", "2026-10-06", "--dataset", "papers", "--shard", "0", *TARGET
    )
    assert code == 1
    assert "Error: part-0.gz: the gzip stream" in output and "rerun" in output


def test_importing_the_package_turns_prefect_telemetry_off() -> None:
    env = {"PATH": os.environ["PATH"]}
    code = (
        "import os, openknowledge_pipelines; print(os.environ['PREFECT_SERVER_ANALYTICS_ENABLED'])"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True
    )
    assert result.stdout.strip() == "false"


NO_PREFECT = """
import sys
from contextlib import asynccontextmanager
from click.testing import CliRunner
from openknowledge_contracts.sources import SOURCES
from openknowledge_core.ingestion import DownloadDatasetService
from openknowledge_pipelines import bootstrap, cli
from tests.fakes.ports import PAPERS, PRODUCER, FakeSource, FakeStore, clock

source = FakeSource()
for name, data in PAPERS.items():
    source.add("papers", name, data)

@asynccontextmanager
async def open_service(settings):
    yield DownloadDatasetService(
        catalog=source,
        downloads=source,
        store=FakeStore(),
        producer=PRODUCER,
        clock=clock,
        source=SOURCES["semantic-scholar"],
    )

bootstrap.open_service = open_service
args = ["s2", "download-shard", "--release", "2026-10-06", "--dataset", "papers", "--shard", "0",
        "--bucket", "raw"]
worker_env = {"S2_API_KEY": "k", "BATCH_TASK_INDEX": "0", "BATCH_TASK_COUNT": "1",
              "OKP_SHARD": "0", "OKP_BATCH_OPERATION_ID": "a" * 32}
result = CliRunner().invoke(cli.main, args, env=worker_env)
print(result.exit_code, "prefect" in sys.modules)
"""


def test_admitted_batch_worker_never_loads_prefect() -> None:
    env = {"PATH": os.environ["PATH"], "PYTHONPATH": str(ROOT)}
    result = subprocess.run(
        [sys.executable, "-c", NO_PREFECT], cwd=ROOT, env=env, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.split() == ["0", "False"]


@pytest.mark.usefixtures("prefect_server")
@pytest.mark.parametrize(
    "name,dataset,family",
    [
        ("archive-fulltext", "s2orc_v2", "fulltext"),
        ("archive-specter2", "embeddings-specter_v2", "embeddings"),
    ],
)
@pytest.mark.parametrize("diff", [False, True])
def test_archive_cli_routes_explicit_commands(
    monkeypatch: pytest.MonkeyPatch,
    name: str,
    dataset: str,
    family: str,
    diff: bool,
) -> None:
    deployments.ensure_limits()
    seen: list[DownloadDataset | DownloadDiff] = []

    async def archive(command: DownloadDataset | DownloadDiff) -> DownloadDataset | DownloadDiff:
        seen.append(command)
        return command

    route = f"s2_batch_download_{family}{'_diff' if diff else ''}"
    monkeypatch.setattr(deployments, route, archive)
    for key, value in BATCH_ENV.items():
        monkeypatch.setenv(key, value)
    args = [name, "--release", "2026-10-13", *TARGET]
    if diff:
        args += ["--from-release", "2026-10-06"]
    monkeypatch.delenv("PREFECT_API_URL", raising=False)
    profile = Profile(
        name="shared-archive-test", settings={PREFECT_API_URL: PREFECT_API_URL.value()}
    )
    with use_profile(profile):
        code, output = okp(*args)
    assert code == 0, output
    [command] = seen
    assert command.dataset == dataset
    assert command.release == "2026-10-13"
    assert (command.bucket, command.prefix) == ("raw", "s2")
    assert isinstance(command, DownloadDiff) == diff
    if isinstance(command, DownloadDiff):
        assert command.from_release == "2026-10-06"


@pytest.mark.usefixtures("prefect_server")
@pytest.mark.parametrize(("arguments", "full"), [([], False), (["--full"], True)])
def test_build_read_tables_passes_full_to_the_flow(
    monkeypatch: pytest.MonkeyPatch, arguments: list[str], full: bool
) -> None:
    deployments.ensure_limits()
    seen: list[bool] = []

    class Edges:
        async def build(
            self, producer: object, clock: object, *, full: bool = False
        ) -> BuildReadTablesResult:
            seen.append(full)
            return BuildReadTablesResult(source_releases={}, tables={})

    @asynccontextmanager
    async def open_read_tables(settings: LoadSettings) -> AsyncGenerator[Edges]:
        yield Edges()

    monkeypatch.setattr(bootstrap, "open_read_tables", open_read_tables)
    for key, value in LOAD_ENV.items():
        monkeypatch.setenv(key, value)
    monkeypatch.delenv("PREFECT_API_URL", raising=False)
    profile = Profile(name="read-tables-test", settings={PREFECT_API_URL: PREFECT_API_URL.value()})
    with use_profile(profile):
        code, output = okp("build-read-tables", *arguments)
    assert code == 0, output
    assert seen == [full]


@pytest.mark.parametrize(
    "arguments",
    [["archive-fulltext", "--release", "2026-10-13", *TARGET], ["sync"], ["build-read-tables"]],
)
def test_managed_requires_effective_server_before_flow(
    monkeypatch: pytest.MonkeyPatch, arguments: list[str]
) -> None:
    async def forbidden(command: DownloadDataset | None = None) -> DownloadDataset:
        pytest.fail("must validate server before starting the flow")

    monkeypatch.setattr(deployments, "s2_batch_download_fulltext", forbidden)
    monkeypatch.setattr(deployments, "s2_sync", forbidden)
    monkeypatch.setattr(deployments, "s2_build_read_tables", forbidden)
    with temporary_settings({PREFECT_API_URL: None}):
        code, output = okp(*arguments)
    assert code == 1
    assert "shared control VM Prefect server" in output
    assert "PREFECT_API_URL" in output


@pytest.mark.usefixtures("prefect_server")
def test_archive_missing_limit_fails_before_flow_without_console_traceback(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    capfd: pytest.CaptureFixture[str],
) -> None:
    for key, value in BATCH_ENV.items():
        monkeypatch.setenv(key, value)

    def forbidden(settings: object) -> None:
        pytest.fail("missing limit must not open cloud clients")

    monkeypatch.setattr(bootstrap, "open_batch_download", forbidden)
    deployments.ensure_limits()
    with get_client(sync_client=True) as client:
        client.delete_global_concurrency_limit_by_name(deployments.S2_LIMIT)
        before = {run.id for run in client.read_flow_runs()}
        try:
            caplog.clear()
            result = CliRunner().invoke(
                cli.main, ["s2", "archive-fulltext", "--release", "2026-10-13", *TARGET]
            )
            console = capfd.readouterr()
            assert result.exit_code == 1
            assert "Required shared Prefect limit 'semantic-scholar' is missing" in result.output
            assert "shared control VM server" in result.output
            assert "okp serve" in result.output
            assert "Traceback" not in result.output + console.out + console.err + caplog.text
            assert not any(record.exc_info for record in caplog.records)
            assert {run.id for run in client.read_flow_runs()} == before
        finally:
            deployments.ensure_limits()


@pytest.mark.usefixtures("prefect_server")
def test_archive_unrelated_body_errors_propagate(monkeypatch: pytest.MonkeyPatch) -> None:
    deployments.ensure_limits()
    for key, value in BATCH_ENV.items():
        monkeypatch.setenv(key, value)

    async def broken(command: DownloadDataset) -> DownloadDataset:
        raise RuntimeError("download failed")

    monkeypatch.setattr(deployments, "s2_batch_download_fulltext", broken)
    result = CliRunner().invoke(
        cli.main, ["s2", "archive-fulltext", "--release", "2026-10-13", *TARGET]
    )
    assert isinstance(result.exception, RuntimeError)
    assert str(result.exception) == "download failed"


def test_unreachable_managed_api_fails_before_flow_or_cloud(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def forbidden(*args: object, **kwargs: object) -> None:
        pytest.fail("unreachable preflight must not start a flow or cloud client")

    monkeypatch.setattr(deployments, "s2_batch_download_fulltext", forbidden)
    monkeypatch.setattr(bootstrap, "open_batch_download", forbidden)
    # A bound, non-listening socket reserves the port and reliably refuses connections.
    with socket.socket() as endpoint:
        endpoint.bind(("127.0.0.1", 0))
        url = f"http://127.0.0.1:{endpoint.getsockname()[1]}/api"
        with temporary_settings({PREFECT_API_URL: url}):
            result = CliRunner().invoke(
                cli.main, ["s2", "archive-fulltext", "--release", "2026-10-13", *TARGET]
            )
    assert result.exit_code == 1
    assert "Cannot reach the configured shared control API" in result.output
    assert "PREFECT_API_URL" in result.output
    assert "Traceback" not in result.output
    assert "127.0.0.1" not in result.output


def test_read_base_cli_without_source_key_or_control_api(
    monkeypatch: pytest.MonkeyPatch,
    service: DownloadDatasetService,
    source: FakeSource,
    store: FakeStore,
) -> None:
    import asyncio
    import gzip

    from openknowledge_contracts.sources import SOURCES
    from openknowledge_core.ingestion.archive_progress import ArchiveProgress
    from openknowledge_core.ingestion.consumers import ConsumeBase

    command = ConsumeBase(dataset="s2orc_v2", release="2026-10-13", bucket="raw", prefix="s2")
    source.add(
        "s2orc_v2",
        "part.gz",
        gzip.compress(b'{"corpusid":7,"body":{"text":"Synthetic body","annotations":null}}\n'),
    )

    async def archive() -> None:
        pinned = await service.pin_dataset(command)
        await service.archive_shard(pinned, pinned.shards[0])
        await ArchiveProgress(
            store, service, PRODUCER, clock, SOURCES["semantic-scholar"]
        ).finalize(command)

    asyncio.run(archive())
    before = dict(store.objects)

    @asynccontextmanager
    async def open_store(config: object) -> AsyncGenerator[FakeStore]:
        yield store

    def forbidden(*args: object, **kwargs: object) -> None:
        pytest.fail("read-base must not create source/download clients or write manifests")

    monkeypatch.setattr("openknowledge_adapters.gcs.connect", open_store)
    monkeypatch.setattr("openknowledge_adapters.semantic_scholar.connect", forbidden)
    monkeypatch.setattr(service, "write_manifest", forbidden)
    monkeypatch.delenv("S2_API_KEY", raising=False)
    with temporary_settings({PREFECT_API_URL: None}):
        code, output = okp(
            "read-base",
            "--dataset",
            "s2orc_v2",
            "--release",
            command.release,
            "--max-records",
            "1",
            *TARGET,
        )
    assert code == 0, output
    row = json.loads(output)
    assert row["paper"]["corpusid"] == 7
    assert row["source"]["dataset"] == "s2orc_v2"
    assert row["source"]["release"] == command.release
    assert row["source"]["object_ref"]["generation"] > 0
    assert store.objects == before


@pytest.mark.parametrize("partial_worker", [False, True])
def test_direct_shard_without_complete_worker_context_requires_admission(
    monkeypatch: pytest.MonkeyPatch,
    partial_worker: bool,
) -> None:
    monkeypatch.setenv("S2_API_KEY", "test-key")
    for name in ("BATCH_TASK_INDEX", "BATCH_TASK_COUNT", "OKP_BATCH_OPERATION_ID", "OKP_SHARD"):
        monkeypatch.delenv(name, raising=False)
    if partial_worker:
        monkeypatch.setenv("BATCH_TASK_INDEX", "0")
    with temporary_settings({PREFECT_API_URL: None}):
        code, output = okp(
            "download-shard", "--release", RELEASE, "--dataset", "papers", "--shard", "0", *TARGET
        )
    assert code == 1
    assert "Admission requires the shared PREFECT_API_URL" in output


def test_verify_manifest_remains_read_only_without_admission(
    monkeypatch: pytest.MonkeyPatch,
    service: DownloadDatasetService,
    source: FakeSource,
    store: FakeStore,
) -> None:
    from openknowledge_contracts.sources import SOURCES
    from openknowledge_core.ingestion.archive_progress import ArchiveProgress

    source.add("s2orc_v2", "part.gz", PAPERS["part-0.gz"])
    command = DownloadDataset(dataset="s2orc_v2", release=RELEASE, bucket="raw", prefix="s2")

    async def archive() -> None:
        pinned = await service.pin_dataset(command)
        await service.archive_shard(pinned, pinned.shards[0])
        await service.write_manifest(pinned)

    asyncio.run(archive())
    before = dict(store.objects)

    @asynccontextmanager
    async def progress(settings: PipelineSettings) -> AsyncGenerator[ArchiveProgress]:
        yield ArchiveProgress(store, service, PRODUCER, clock, SOURCES["semantic-scholar"])

    def forbidden() -> None:
        pytest.fail("read-only verification must not acquire admission")

    monkeypatch.setenv("S2_API_KEY", "test-key")
    monkeypatch.setattr(bootstrap, "open_archive_progress", progress)
    monkeypatch.setattr(admission, "execution", forbidden)
    with temporary_settings({PREFECT_API_URL: None}):
        code, output = okp(
            "verify-base-manifest", "--dataset", "s2orc_v2", "--release", RELEASE, *TARGET
        )
    assert code == 0, output
    assert json.loads(output)["ref"]["path"]["bucket"] == "raw"
    assert store.objects == before


@pytest.mark.parametrize("measured", [False, True])
def test_load_refuses_before_opening_regular_or_telemetry_clients(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, measured: bool
) -> None:
    for key, value in LOAD_ENV.items():
        monkeypatch.setenv(key, value)

    def forbidden(*args: object, **kwargs: object) -> None:
        pytest.fail("closed admission must not open load or telemetry clients")

    monkeypatch.setattr(bootstrap, "open_load_service", forbidden)
    monkeypatch.setattr(bootstrap, "open_measured_load", forbidden)
    options = ["--measurement-report", str(tmp_path / "measurement.json")] if measured else []
    with temporary_settings({PREFECT_API_URL: None}):
        code, output = okp("load", "--release", RELEASE, "--dataset", "papers", *TARGET, *options)
    assert code == 1
    assert "Managed commands require the shared control VM Prefect server" in output


@pytest.mark.parametrize("action", ["status", "close", "open"])
def test_admission_command_failure_does_not_claim_closure(
    monkeypatch: pytest.MonkeyPatch, action: str
) -> None:
    def lost_response(action: str) -> admission.AdmissionStatus:
        raise OSError("response lost after commit; secret diagnostic")

    monkeypatch.setattr(admission, "status", lost_response)
    result = CliRunner().invoke(cli.main, ["admission", action])
    assert result.exit_code == 1
    assert "state may be uncertain" in result.output
    assert "inspect status before retrying" in result.output
    assert "closed" not in result.output
    assert "secret diagnostic" not in result.output


def test_search_requires_the_managed_server(monkeypatch: pytest.MonkeyPatch) -> None:
    with temporary_settings({PREFECT_API_URL: None}):
        result = CliRunner().invoke(cli.main, ["search", "index"])
    assert result.exit_code == 1
    assert "Managed commands require" in result.output


@pytest.mark.parametrize("scenario", ["busy", "success", "failure"])
def test_measured_cli_capacity_preserves_report_and_load_outcome(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    wired: DownloadDatasetService,
    store: FakeStore,
    scenario: str,
) -> None:
    from types import SimpleNamespace

    from prefect.concurrency.asyncio import ConcurrencySlotAcquisitionError

    from openknowledge_core.ingestion import LoadDataset, LoadDatasetResult
    from openknowledge_core.ingestion.errors import TableRejected
    from openknowledge_core.ingestion.measurement import LoadObservation, LoadSnapshot
    from openknowledge_core.ingestion.ports import LoadTelemetry

    for key, value in LOAD_ENV.items():
        monkeypatch.setenv(key, value)
    command = DownloadDataset(bucket="raw", prefix="s2", dataset="papers", release=RELEASE)

    async def archive() -> None:
        pinned = await wired.pin_dataset(command)
        for shard in pinned.shards:
            await wired.archive_shard(pinned, shard)
        await wired.write_manifest(pinned)

    asyncio.run(archive())
    events: list[str] = []

    def require(limits: tuple[str, ...]) -> None:
        assert limits == (deployments.LOAD_LIMIT,)

    @asynccontextmanager
    async def capacity(*, wait: bool = True) -> AsyncGenerator[None]:
        assert not wait
        events.append("capacity")
        if scenario == "busy":
            raise ConcurrencySlotAcquisitionError("busy ClickHouse")
        yield
        events.append("capacity released")

    @asynccontextmanager
    async def admitted() -> AsyncGenerator[None]:
        assert events == ["capacity"]
        events.append("admitted")
        yield
        events.append("admission released")

    class Telemetry:
        async def snapshot(self, dataset: str) -> LoadSnapshot:
            events.append("snapshot")
            return LoadSnapshot(captured_at=clock())

    applied = FakeApplied()

    @asynccontextmanager
    async def opened(
        settings: LoadSettings,
    ) -> AsyncGenerator[tuple[LoadDatasetService, LoadObservation, LoadTelemetry]]:
        assert events == ["capacity", "admitted"]
        observation = LoadObservation()
        tables = FakeTables(store)
        if scenario == "failure":
            tables.failures.append(TableRejected("synthetic insert failure"))
        yield (
            LoadDatasetService(
                store=store,
                tables=tables,
                applied=applied,
                producer=PRODUCER,
                clock=clock,
                observer=observation,
            ),
            observation,
            Telemetry(),
        )

    def flows(service: LoadDatasetService, settings: LoadSettings) -> SimpleNamespace:
        async def dataset(command: LoadDataset) -> LoadDatasetResult:
            prepared = await service.prepare(command)
            outcomes = [
                await service.load_object(prepared, entry) for entry in prepared.manifest.entries
            ]
            return await service.finish(prepared, outcomes)

        return SimpleNamespace(dataset=dataset)

    monkeypatch.setattr(cli, "_require_managed_server", require)
    monkeypatch.setattr(deployments, "one_clickhouse_loader", capacity)
    monkeypatch.setattr(admission, "execution", admitted)
    monkeypatch.setattr(bootstrap, "open_measured_load", opened)
    monkeypatch.setattr(bootstrap, "load_flows", flows)
    path = tmp_path / "measurement.json"
    args = [
        "load",
        "--release",
        RELEASE,
        "--dataset",
        "papers",
        *TARGET,
        "--measurement-report",
        str(path),
    ]
    code, output = okp(*args)
    if scenario == "busy":
        assert code == 1 and "retry when free" in output
        assert events == ["capacity"]
        assert path.read_text() == ""
    else:
        report = json.loads(path.read_text())
        assert report["status"] == ("completed" if scenario == "success" else "failed")
        assert events.count("snapshot") == 2
        if scenario == "failure":
            assert code == 1 and "synthetic insert failure" in output
            assert report["error_type"] == "TableRejected"
            assert applied.records == []
        else:
            assert code == 0, output
            assert len(applied.records) == 1
            assert events[-2:] == ["admission released", "capacity released"]
    before = path.read_bytes()
    code, output = okp(*args)
    assert code == 1 and "choose a new writable file" in output
    assert path.read_bytes() == before


@pytest.mark.parametrize("outcome", ["completed", "failed", "missing"])
def test_search_cli_runs_the_managed_flow(monkeypatch: pytest.MonkeyPatch, outcome: str) -> None:
    from uuid import UUID

    import prefect.deployments
    from prefect.client.schemas.objects import FlowRun
    from prefect.exceptions import ObjectNotFound
    from prefect.states import Completed, Failed

    from openknowledge_pipelines.index_deployment import DEPLOYMENT_NAME

    checked: list[tuple[str, ...]] = []
    monkeypatch.setattr(cli, "_require_managed_server", checked.append)
    run = FlowRun(
        name="manual-index",
        flow_id=UUID(int=1),
        state=Completed() if outcome == "completed" else Failed(),
    )

    def run_search(name: str) -> FlowRun:
        assert name == DEPLOYMENT_NAME
        if outcome == "missing":
            raise ObjectNotFound(RuntimeError("deployment missing"))
        return run

    monkeypatch.setattr(prefect.deployments, "run_deployment", run_search)
    for name in (*LOAD_ENV, *SEARCH_ENV, "S2_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    result = CliRunner().invoke(cli.main, ["search", "index"])
    assert result.exit_code == (0 if outcome == "completed" else 1), result.output
    assert checked == [(admission.NAME,)]
    if outcome == "missing":
        assert f"{DEPLOYMENT_NAME} is not served yet" in result.output
        assert "serve-index on the OpenSearch VM" in result.output
    else:
        assert run.name in result.output and str(run.id) in result.output
        assert ("Completed" if outcome == "completed" else "Failed") in result.output


OPENALEX_RELEASE = "2026-10-06"
OA_TARGET = ["--bucket", "raw"]


@pytest.mark.parametrize(
    "args",
    [[], ["pin"], ["archive"], ["load"], ["download-shard"]],
    ids=lambda args: " ".join(args) or "group",
)
def test_openalex_helps_work_with_an_empty_environment(
    monkeypatch: pytest.MonkeyPatch, args: list[str]
) -> None:
    for name in (*BATCH_ENV, "OKP_SHARD"):
        monkeypatch.delenv(name, raising=False)
    code, output = okp_oa(*args, "--help")
    assert code == 0, output


@pytest.mark.usefixtures("oa_wired")
def test_openalex_pin_archives_the_manifest_under_openalex(store: FakeStore) -> None:
    code, output = okp_oa("pin", "--release", OPENALEX_RELEASE, *OA_TARGET)
    assert code == 0, output
    assert json.loads(output)["record"]["name"] == f"openalex/{OPENALEX_RELEASE}/release.json"


@pytest.mark.usefixtures("prefect_server")
def test_openalex_load_selects_tables_without_an_s2_key(
    monkeypatch: pytest.MonkeyPatch, oa_wired: DownloadDatasetService, store: FakeStore
) -> None:
    deployments.ensure_limits()
    archive = s2_download_flow(oa_wired, task_retries=0, retry_delay_seconds=0)
    for dataset in ("sources", "works"):
        command = DownloadDataset(
            release=OPENALEX_RELEASE, dataset=dataset, bucket="raw", prefix="openalex"
        )
        asyncio.run(archive(command))
    tables = FakeTables(store, archive={"works-abstracts": "works"})

    @asynccontextmanager
    async def open_load_service(settings: LoadSettings) -> AsyncGenerator[LoadDatasetService]:
        yield LoadDatasetService(
            store=store, tables=tables, applied=FakeApplied(), producer=PRODUCER, clock=clock
        )

    monkeypatch.setattr(bootstrap, "open_load_service", open_load_service)
    for name, value in {**LOAD_ENV, "OKP_OPENALEX_LOAD_PARALLELISM": "2"}.items():
        monkeypatch.setenv(name, value)
    code, output = okp_oa(
        "load",
        "--release",
        OPENALEX_RELEASE,
        *OA_TARGET,
        "--dataset",
        "works-abstracts",
        "--dataset",
        "sources",
        "--dataset",
        "works",
    )
    assert code == 0, output
    result = json.loads(output.splitlines()[-1])
    loads = [result[name] for name in ("sources", "works", "abstracts")]
    assert [(load["table"], load["loaded"]) for load in loads] == [
        ("sources", 2),
        ("works", 2),
        ("works-abstracts", 2),
    ]
    assert {load["live_rows"] for load in loads} == {14}


def test_openalex_load_rejects_unknown_dataset_before_connecting() -> None:
    code, output = okp_oa(
        "load", "--release", OPENALEX_RELEASE, *OA_TARGET, "--dataset", "works-deleted"
    )
    assert code == 2
    assert "unknown OpenAlex --dataset works-deleted" in output
    assert "works-references" in output


@pytest.mark.usefixtures("oa_wired")
def test_openalex_download_shard_archives_without_an_s2_key(
    monkeypatch: pytest.MonkeyPatch, store: FakeStore
) -> None:
    monkeypatch.setenv("OKP_SHARD", "0")
    code, output = okp_oa(
        "download-shard", "--release", OPENALEX_RELEASE, "--dataset", "works", *OA_TARGET
    )
    assert code == 0, output
    receipt = ShardReceipt.from_json(
        store.data(ObjectPath.model_validate(json.loads(output)["receipt"]))
    )
    assert (receipt.source, receipt.gzip_members, receipt.records) == ("openalex", 0, 10)


@pytest.mark.usefixtures("oa_wired")
def test_a_batch_job_carries_arguments_that_download_shard_parses(
    monkeypatch: pytest.MonkeyPatch, store: FakeStore
) -> None:
    config = batch.BatchConfig(
        project="p",
        region="europe-west4",
        service_account="download@p.iam.gserviceaccount.com",
        network="n",
        subnetwork="s",
        image="repo/pipelines@sha256:" + "a" * 64,
        machine_type="e2-standard-2",
        parallelism=8,
        max_run_seconds=3600,
        poll_seconds=0.01,
        environment={},
        secrets={},
    )
    job = ShardJob(
        source="openalex",
        release_id=OPENALEX_RELEASE,
        dataset="authors",
        bucket="raw",
        prefix="openalex",
        shards=(1,),
    )
    group = job_spec(config, job)["taskGroups"][0]
    [runnable] = group["taskSpec"]["runnables"]
    group_name, *args = runnable["container"]["commands"]
    env = {
        **group["taskEnvironments"][0]["variables"],
        "OKP_BATCH_OPERATION_ID": job.operation_id.hex,
        "BATCH_TASK_INDEX": "0",
        "BATCH_TASK_COUNT": "1",
    }

    @asynccontextmanager
    async def refused() -> AsyncGenerator[None]:
        pytest.fail("a Batch task runs inside its operation's admission")
        yield  # pragma: no cover

    monkeypatch.setattr(admission, "execution", refused)
    result = CliRunner().invoke(cli.main, [group_name, *args], env=env)
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["receipt"]["name"].startswith(
        f"openalex/{OPENALEX_RELEASE}/authors/updated_date="
    )


@pytest.mark.usefixtures("prefect_server")
def test_openalex_archive_covers_every_dataset_with_works_first(
    monkeypatch: pytest.MonkeyPatch, oa_wired: DownloadDatasetService
) -> None:
    jobs = FakeJobs(oa_wired, failing=set())

    @asynccontextmanager
    async def open_openalex_download(settings: object) -> AsyncGenerator[tuple[object, FakeJobs]]:
        yield oa_wired, jobs

    monkeypatch.setattr(bootstrap, "open_openalex_download", open_openalex_download)
    for name, value in BATCH_ENV.items():
        if name not in ("S2_API_KEY", "OKP_BATCH_S2_KEY_SECRET"):
            monkeypatch.setenv(name, value)
    code, output = okp_oa("archive", "--release", OPENALEX_RELEASE, *OA_TARGET)
    assert code == 0, output
    done = [result["dataset"] for result in json.loads(output.splitlines()[-1])["datasets"]]
    assert done[0] == "works"
    assert sorted(done) == sorted(SOURCES["openalex"].datasets)
    assert {job.dataset for job in jobs.jobs} == set(done)


@pytest.mark.usefixtures("oa_wired")
def test_openalex_archive_refuses_a_dataset_it_does_not_archive() -> None:
    code, output = okp_oa(
        "archive", "--release", OPENALEX_RELEASE, "--dataset", "papers", *OA_TARGET
    )
    assert code == 2
    assert "Unsupported archive dataset: papers" in output


def test_an_embed_task_finds_its_shard_by_its_batch_index(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from openknowledge_pipelines import cli

    monkeypatch.setenv("OKP_BATCH_OPERATION_ID", "0" * 31 + "7")
    monkeypatch.setenv("OKP_SHARDS", "15,255-257")
    monkeypatch.setenv("BATCH_TASK_INDEX", "2")
    assert cli._embed_worker() == 256  # pyright: ignore[reportPrivateUsage]
    monkeypatch.setenv("BATCH_TASK_INDEX", "4")
    assert cli._embed_worker() is None  # pyright: ignore[reportPrivateUsage]
    monkeypatch.delenv("OKP_SHARDS")
    assert cli._embed_worker() is None  # pyright: ignore[reportPrivateUsage]


def test_embedding_run_commands_are_listed() -> None:
    from click.testing import CliRunner

    from openknowledge_pipelines.cli import main

    result = CliRunner().invoke(main, ["embeddings", "--help"])
    for name in ("plan", "export", "embed", "embed-shard", "report", "validate", "cleanup-inputs"):
        assert f"  {name} " in result.output


def okp_run(command: str, run: str, *args: str) -> tuple[int, str]:
    options = ["--run", run, "--bucket", "curated", *args]
    result = CliRunner().invoke(cli.main, ["embeddings", command, *options], terminal_width=200)
    return result.exit_code, result.output


def test_only_plan_and_export_name_topic_runs_and_the_rest_refuse_them() -> None:
    topic, granite = "openalex-topic-v2-r1", "granite-r2-v1"
    shards = ("--shards", "all")
    for name, options in (("plan", ()), ("export", shards)):
        _, output = okp_run(name, topic, "--help")
        assert f"one of {granite}, or the topic run, one of {topic};" in output
        code, output = okp_run(name, "other", *options)
        assert code == 2 and f"embedding runs: {granite}; topic runs: {topic}" in output, output
        code, output = okp_run(name, "A", *options)
        assert code == 2 and f"{granite}, or a topic run, one of {topic}" in output, output
    for name, options in (
        ("embed", (*shards, "--max-tasks", "1", "--max-vm-hours", "1")),
        ("embed-shard", ("--shard", "0")),
        ("report", (*shards, "--name", "all")),
        ("validate", (*shards, "--name", "all")),
        ("cleanup-inputs", ()),
    ):
        assert "topic" not in okp_run(name, topic, "--help")[1]
        code, output = okp_run(name, topic, *options)
        assert code == 2 and f"no run '{topic}'; known runs: {granite}\n" in output, output


def test_export_reads_the_source_of_its_run(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    read: list[str] = []

    class Export:
        def __init__(self, *, source: str, **_: object) -> None:
            read.append(source)

        async def export(self, command: object) -> ExportResult:
            return ExportResult(selected=0, exported=(), skipped=0, rows=0)

    @asynccontextmanager
    async def opened(*_: object, **__: object) -> AsyncGenerator[SimpleNamespace]:
        yield SimpleNamespace(embedding_inputs="embedding", topic_inputs="topic", applied=None)

    def managed(limits: object) -> None: ...

    monkeypatch.setattr(cli, "_require_managed_server", managed)
    monkeypatch.setattr(deployments, "one_clickhouse_reader", opened)
    monkeypatch.setattr(admission, "execution", opened)
    monkeypatch.setattr(gcs, "connect", opened)
    monkeypatch.setattr(clickhouse, "connect", opened)
    monkeypatch.setattr(bootstrap, "InputExport", Export)
    for name, value in LOAD_ENV.items():
        monkeypatch.setenv(name, value)
    for run in ("granite-r2-v1", "openalex-topic-v2-r1"):
        code, output = okp_run("export", run, "--shards", "all")
        assert code == 0, output
    assert read == ["embedding", "topic"]
