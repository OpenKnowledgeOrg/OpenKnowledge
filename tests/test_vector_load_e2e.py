"""okp embeddings load-vectors against ClickHouse and fake GCS in Docker, which CI must have."""

from __future__ import annotations

import asyncio
import json
import re
from collections.abc import Awaitable, Callable, Iterator
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest
from click.testing import CliRunner
from pydantic import HttpUrl, SecretStr

from openknowledge_adapters import clickhouse, gcs
from openknowledge_contracts.manifests import ObjectPath
from openknowledge_core.embedding_runs import (
    ClickHouseVectorLookup,
    EmbeddingBatch,
    RunPaths,
    RunValidation,
    ValidateRun,
    vector_load,
)
from openknowledge_core.embedding_runs.shards import l2_normalize, write_lookup_rows
from openknowledge_pipelines import cli
from tests import test_load_e2e as load_e2e
from tests.clickhouse_local import MIGRATIONS
from tests.fakes.embedding_run import (
    CONFIG,
    WIDTH,
    Vectors,
    put_plan,
    put_shard,
    raw_vectors,
    write_shard,
)
from tests.fakes.ports import clock

# The same compose stack, started once more for this module, and the same skip without Docker.
ports = load_e2e.ports
pytestmark = load_e2e.pytestmark

PATHS = RunPaths(bucket="openknowledge-508216-curated", run=CONFIG.run)
ROWS = 500


def test_the_merge_headroom_follows_from_the_tables_own_limits() -> None:
    (migration,) = MIGRATIONS.glob("*_create_paper_vectors.sql")
    settings = dict(re.findall(r"(\w+) = (\d+)", migration.read_text()))
    merging = 32 * int(settings["max_bytes_to_merge_at_max_space_in_pool"])
    # What the 1,500 GB pd-balanced disk can write until replaced parts are found and removed.
    stay = int(settings["old_parts_lifetime"]) + int(settings["max_cleanup_delay_period"]) + 5
    replaced = 560 * 2**20 * stay
    assert merging + replaced <= vector_load.MERGE_HEADROOM <= merging + replaced + 2**30


def papers(shard: int, *, seed: int | None = None) -> dict[int, Vectors]:
    raw = raw_vectors(ROWS, shard if seed is None else seed)
    raw[3, -9:] = 0  # zero bytes at the end must stay
    return {shard * WIDTH + 7 * row: raw[row] for row in range(ROWS)}


@pytest.fixture
def on_gcs(ports: dict[str, str]) -> Callable[[Callable[[gcs.GcsArtifactStore], Any]], None]:
    config = gcs.GcsConfig(
        request_timeout_seconds=60,
        min_transfer_rate=1024,
        api_root=f"http://127.0.0.1:{ports['GCS_PORT']}",
    )

    def call(work: Callable[[gcs.GcsArtifactStore], Awaitable[None]]) -> None:
        async def run() -> None:
            async with gcs.connect(config) as store:
                await work(store)

        asyncio.run(run())

    return call


@pytest.fixture
def sql(ports: dict[str, str]) -> Iterator[Callable[[str], str]]:
    """Runs a statement as the loader's own user, on a table that starts empty."""

    def call(statement: str) -> str:
        response = httpx.post(
            f"http://127.0.0.1:{ports['CLICKHOUSE_PORT']}",
            params={"database": "openknowledge", "query": statement},
            headers={"X-ClickHouse-User": "openknowledge", "X-ClickHouse-Key": "openknowledge"},
        )
        assert response.is_success, response.text
        return response.text.strip()

    call("TRUNCATE TABLE paper_vectors")
    yield call


async def validate(store: gcs.GcsArtifactStore) -> None:
    command = ValidateRun(bucket=PATHS.bucket, run=CONFIG.run, shards="all", name="all")
    assert (await RunValidation(store, clock).validate(command)).passed


@pytest.fixture
def run_of_five(
    ports: dict[str, str], on_gcs: Callable[[Callable[[gcs.GcsArtifactStore], Any]], None]
) -> None:
    """Shards 0 to 3 are done and 4 has no text; a validation of all five has passed."""
    httpx.post(
        f"http://127.0.0.1:{ports['GCS_PORT']}/storage/v1/b",
        params={"project": "e2e"},
        json={"name": PATHS.bucket},
    )

    async def work(store: gcs.GcsArtifactStore) -> None:
        await put_plan(store, PATHS, 5)
        for shard in range(4):
            await put_shard(store, PATHS, shard, papers(shard))
        await put_shard(store, PATHS, 4, {})
        await validate(store)

    on_gcs(work)


@pytest.fixture
def okp(ports: dict[str, str], monkeypatch: pytest.MonkeyPatch) -> Callable[..., tuple[int, str]]:
    # Sized for the production table; on a CI runner's disk it alone would pass the limit.
    monkeypatch.setattr(vector_load, "MERGE_HEADROOM", 0)

    def call(*args: str, name: str = "load-vectors") -> tuple[int, str]:
        command = ["embeddings", name, "--run", CONFIG.run, "--bucket", PATHS.bucket]
        env = {
            "OKP_CLICKHOUSE_URL": f"http://127.0.0.1:{ports['CLICKHOUSE_PORT']}",
            "CLICKHOUSE_PASSWORD": "openknowledge",
            "OKP_GCS_API_ROOT": f"http://127.0.0.1:{ports['GCS_PORT']}",
        }
        result = CliRunner().invoke(cli.main, [*command, "--shards", "all", *args], env=env)
        return result.exit_code, result.output

    return call


def report(output: str) -> dict[str, Any]:
    return json.loads(output[output.index("{") :])


def look_up(ports: dict[str, str], corpusids: list[int], run: str = CONFIG.run) -> EmbeddingBatch:
    config = clickhouse.ClickHouseConfig(
        url=HttpUrl(f"http://127.0.0.1:{ports['CLICKHOUSE_PORT']}"),
        user="openknowledge",
        password=SecretStr("openknowledge"),
        timeout_seconds=60,
    )

    async def work() -> EmbeddingBatch:
        async with clickhouse.connect(config) as ch:
            lookup = ClickHouseVectorLookup(ch.paper_vectors(run), CONFIG.dim, "granite", run=run)
            return await lookup.get_vectors(corpusids)

    return asyncio.run(work())


def assert_found(batch: EmbeddingBatch, wanted: dict[int, Vectors]) -> None:
    assert (list(batch.vectors), batch.missing) == (list(wanted), ())
    found, raw = np.stack(list(batch.vectors.values())), np.stack(list(wanted.values()))
    np.testing.assert_allclose(np.linalg.norm(found, axis=1), 1.0, atol=1e-5)
    np.testing.assert_allclose(found, l2_normalize(raw), atol=2e-3)


@pytest.mark.usefixtures("run_of_five")
def test_an_incomplete_run_is_refused_then_loaded_once_it_is_whole_and_not_twice(
    ports: dict[str, str],
    sql: Callable[[str], str],
    okp: Callable[..., tuple[int, str]],
    on_gcs: Callable[[Callable[[gcs.GcsArtifactStore], Any]], None],
) -> None:
    async def lose(store: gcs.GcsArtifactStore) -> None:
        stored = await store.stat(PATHS.vector_receipt(2))
        assert stored is not None
        assert await store.delete(stored.ref.path, stored.ref.generation)

    async def embed(store: gcs.GcsArtifactStore) -> None:
        await put_shard(store, PATHS, 2, papers(2))

    on_gcs(lose)
    code, output = okp()
    assert code == 1
    assert "shards 2 changed since" in output
    assert '"passed":false' in okp("--name", "all", name="validate")[1]
    code, output = okp("--dry-run")
    planned = report(output)
    assert (code, planned["to_load"], planned["missing"]) == (0, 3, "2")
    code, output = okp()
    assert code == 1
    assert "okp embeddings validate --shards all --name all first; nothing was loaded" in output
    assert sql("SELECT count() FROM paper_vectors") == "0"

    on_gcs(embed)
    code, output = okp("--name", "all", name="validate")
    assert code == 0, output
    code, output = okp()
    assert code == 0, output
    assert report(output)["to_load_rows"] == 4 * ROWS
    held = sql("SELECT count(), uniqExact(corpusid) FROM paper_vectors")
    assert held.split() == [str(4 * ROWS)] * 2
    code, output = okp()
    assert (code, report(output)["already_loaded"], report(output)["to_load"]) == (0, 4, 0)
    assert sql("SELECT count() FROM paper_vectors") == str(4 * ROWS)

    wanted = {**papers(3), **papers(0)}
    assert_found(look_up(ports, list(wanted)), wanted)
    assert look_up(ports, [1, 4 * WIDTH]).missing == (1, 4 * WIDTH)


@pytest.mark.usefixtures("run_of_five")
def test_a_load_that_broke_off_resumes_where_it_stopped(
    ports: dict[str, str],
    sql: Callable[[str], str],
    okp: Callable[..., tuple[int, str]],
    on_gcs: Callable[[Callable[[gcs.GcsArtifactStore], Any]], None],
) -> None:
    # A validation compares receipts only, so it misses a row that both claim and the file lacks.
    kept: dict[ObjectPath, bytes] = {}

    async def damage(store: gcs.GcsArtifactStore) -> None:
        for path in (PATHS.input_receipt(1), PATHS.vector_receipt(1)):
            stored = await store.stat(path)
            assert stored is not None
            stream = await store.open_read(stored.ref)
            kept[path] = b"".join([chunk async for chunk in stream.chunks])
            receipt = json.loads(kept[path])
            receipt["rows"] += 1
            receipt["rows_by_text_source"]["s2_abstract"] += 1
            await store.replace(path, json.dumps(receipt).encode(), content_type="application/json")
        await validate(store)

    async def repair(store: gcs.GcsArtifactStore) -> None:
        for path, data in kept.items():
            await store.replace(path, data, content_type="application/json")
        await validate(store)

    on_gcs(damage)
    code, output = okp()
    assert code == 1
    assert f"shard 1 has {ROWS} rows, but its receipt says {ROWS + 1}" in output
    shards = f"SELECT DISTINCT intDiv(corpusid, {WIDTH}) AS shard FROM paper_vectors ORDER BY shard"
    assert sql(shards).split() == ["0"]

    on_gcs(repair)
    # Part of a shard, as a hand-made or damaged insert would leave it.
    sql(f"ALTER TABLE paper_vectors DELETE WHERE corpusid = {7 * 5} SETTINGS mutations_sync = 1")
    code, output = okp()
    assert code == 0, output
    assert (report(output)["already_loaded"], report(output)["to_load"]) == (0, 4)
    # Shard 0 now has every paper but one twice until a merge; a lookup returns each once.
    wanted = papers(0) | papers(1)
    assert_found(look_up(ports, list(wanted)), wanted)
    assert report(okp()[1])["to_load"] == 0


@pytest.mark.usefixtures("run_of_five")
def test_a_disk_that_would_pass_the_limit_is_refused_before_any_insert(
    sql: Callable[[str], str], okp: Callable[..., tuple[int, str]]
) -> None:
    # The share ClickHouse reports of the machine's own disk is always above this.
    code, output = okp("--max-disk-share", "0.0001")
    assert code == 1
    assert "above 0%; nothing was loaded" in output
    assert sql("SELECT count() FROM paper_vectors") == "0"
    code, output = okp("--max-disk-share", "0.9")
    assert code == 2
    assert "0.9 is not in the range" in output


def test_a_second_run_leaves_the_first_alone_and_the_latest_load_wins(
    ports: dict[str, str], sql: Callable[[str], str], tmp_path: Path
) -> None:
    config = clickhouse.ClickHouseConfig(
        url=HttpUrl(f"http://127.0.0.1:{ports['CLICKHOUSE_PORT']}"),
        user="openknowledge",
        password=SecretStr("openknowledge"),
        timeout_seconds=60,
    )
    old, new, other = papers(0), papers(0, seed=8), papers(0, seed=9)
    files: list[Path] = []
    for name, held in (("old", old), ("new", new), ("other", other)):
        shard, rows = tmp_path / f"{name}.shard", tmp_path / name
        write_shard(shard, list(held), np.stack(list(held.values())))
        write_lookup_rows(shard, rows, CONFIG, 0)
        files.append(rows)

    async def work() -> None:
        async with clickhouse.connect(config) as ch:
            table = ch.paper_vectors(CONFIG.run)
            assert await table.insert(files[0], 1) == ROWS
            await ch.paper_vectors("other").insert(files[2], 5)
            await asyncio.sleep(0.01)
            await table.insert(files[1], 2)
            assert await table.papers(WIDTH, range(3)) == {0: {2: ROWS}}
            assert await ch.paper_vectors("other").papers(WIDTH, range(3)) == {0: {5: ROWS}}

    sql("SYSTEM STOP MERGES paper_vectors")
    try:
        asyncio.run(work())
        assert sql("SELECT count() FROM paper_vectors") == str(3 * ROWS)
        assert_found(look_up(ports, list(new)), new)
        assert_found(look_up(ports, list(other), "other"), other)
    finally:
        sql("SYSTEM START MERGES paper_vectors")
    sql(f"ALTER TABLE paper_vectors DROP PARTITION '{CONFIG.run}'")
    assert look_up(ports, [0]).missing == (0,)
    assert_found(look_up(ports, list(other), "other"), other)
