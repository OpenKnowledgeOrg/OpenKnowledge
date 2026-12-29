"""The load of a run's int8 vectors, over an in-memory table; the e2e test uses ClickHouse."""

import json
from pathlib import Path
from typing import Any, cast

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from openknowledge_core.embedding_runs import (
    TAG_RUNS,
    CleanupInputs,
    DiskSpace,
    InputCleanup,
    LoadVectors,
    LoadVectorsResult,
    RunPaths,
    RunRefused,
    RunValidation,
    ShardInvalid,
    ValidateRun,
    VectorLoad,
)
from openknowledge_core.embedding_runs.shards import write_lookup_rows
from openknowledge_core.ingestion.errors import TableUnavailable
from tests.fakes.embedding_run import (
    CONFIG,
    WIDTH,
    FakeRunStore,
    put_plan,
    put_shard,
    raw_vectors,
    write_shard,
)
from tests.fakes.ports import clock

PATHS = RunPaths(bucket="curated", run=CONFIG.run)
GIB = 2**30


class Table:
    """Keeps the latest row per paper, and fails or fills up when told to."""

    def __init__(self, *, total: int = 1_477 * GIB, used: int = 919 * GIB) -> None:
        self.rows: dict[int, tuple[int, bytes, float]] = {}
        self.inserted: list[int] = []
        self.total, self.used = total, used
        self.grows = 0
        self.freed: list[int] = []
        """What each further look at the disk finds gone, as when old parts are removed."""
        self.values = CONFIG.dim
        self.lost_answers = 0
        self.loses_rows = False

    async def dim(self) -> int:
        return self.values

    async def disk(self) -> DiskSpace:
        if self.freed and self.inserted:
            self.used -= self.freed.pop(0)
        return DiskSpace(total=self.total, used=self.used)

    async def papers(self, width: int, shards: range) -> dict[int, dict[int, int]]:
        found: dict[int, dict[int, int]] = {}
        for corpusid, (generation, _, _) in self.rows.items():
            if corpusid // width in shards:
                counts = found.setdefault(corpusid // width, {})
                counts[generation] = counts.get(generation, 0) + 1
        return found

    async def insert(self, file: Path, generation: int) -> int:
        rows: list[dict[str, Any]] = pq.read_table(file).to_pylist()  # pyright: ignore[reportUnknownMemberType]
        self.inserted.append(rows[0]["corpusid"] // WIDTH)
        self.used += self.grows
        for row in rows[1:] if self.loses_rows else rows:
            self.rows[row["corpusid"]] = (generation, row["vector_int8"], row["scale"])
        if self.lost_answers:
            self.lost_answers -= 1
            raise TableUnavailable("the connection dropped")
        return len(rows)


async def a_run(shards: int = 5, *, missing: tuple[int, ...] = ()) -> FakeRunStore:
    """Three papers in each shard but the last, which has no text to embed."""
    store = FakeRunStore()
    await put_plan(store, PATHS, shards)
    for shard in range(shards):
        if shard not in missing:
            papers = {shard * WIDTH + row: raw_vectors(3, shard)[row] for row in range(3)}
            await put_shard(store, PATHS, shard, {} if shard == shards - 1 else papers)
    await validate(store)
    return store


async def validate(store: FakeRunStore, **options: str) -> None:
    command = {"bucket": "curated", "run": CONFIG.run, "shards": "all", "name": "all", **options}
    await RunValidation(store, clock).validate(ValidateRun.model_validate(command))


async def load(store: FakeRunStore, table: Table, **options: Any) -> LoadVectorsResult:  # noqa: ANN401
    command = LoadVectors.model_validate(
        {"bucket": "curated", "run": CONFIG.run, "shards": "all", **options}
    )
    service = VectorLoad(store, table, retry_delays=(0.0,), room_delays=(0.001,) * 3)
    return await service.load(command)


async def test_shards_are_loaded_once_in_ascending_order() -> None:
    store, table = await a_run(), Table()
    first = await load(store, table)
    assert table.inserted == [0, 1, 2, 3]
    assert (first.to_load, first.to_load_rows, first.already_loaded) == (4, 12, 0)
    again = await load(store, table)
    assert table.inserted == [0, 1, 2, 3]
    assert (again.to_load, again.already_loaded, again.missing) == (0, 4, "")


async def test_a_rerun_loads_shards_that_are_partial_or_were_embedded_again() -> None:
    store, table = await a_run(), Table()
    await load(store, table)
    del table.rows[1 * WIDTH + 2]
    await put_shard(store, PATHS, 3, {3 * WIDTH + row: raw_vectors(3, 9)[row] for row in range(3)})
    await validate(store)
    table.inserted.clear()
    assert (await load(store, table)).to_load == 2
    assert table.inserted == [1, 3]


async def test_only_a_run_that_passed_validation_as_a_whole_is_loaded() -> None:
    store, table = await a_run(missing=(1, 2)), Table()
    refused = r"validation-all.json is missing, failed or .* --shards all --name all first; nothing"
    with pytest.raises(RunRefused, match=refused):
        await load(store, table, shards="0")
    await validate(store, shards="0,3-4")  # passes, but says nothing of the other shards
    with pytest.raises(RunRefused, match=refused):
        await load(store, table, shards="0")
    for shard in (1, 2):
        await put_shard(store, PATHS, shard, {shard * WIDTH: raw_vectors(1)[0]})
    await validate(store, name="again")
    with pytest.raises(RunRefused, match=refused):
        await load(store, table)
    assert table.inserted == []
    assert (await load(store, table, validation="again")).to_load == 4


async def test_a_shard_embedded_again_needs_another_validation() -> None:
    store, table = await a_run(), Table()
    await put_shard(store, PATHS, 3, {3 * WIDTH: raw_vectors(1)[0]})
    with pytest.raises(RunRefused, match=r"shards 3 changed since .*; validate again"):
        await load(store, table)
    assert (await load(store, table, shards="0-2")).to_load == 3
    await validate(store)
    assert (await load(store, table)).to_load == 1


async def test_a_receipt_that_changed_beside_the_same_vectors_needs_another_validation() -> None:
    store, table = await a_run(), Table()
    path = PATHS.vector_receipt(1)
    receipt = json.loads(store.data(path))
    receipt["rows"] = 0  # which a load would take for a shard with nothing to insert
    await store.replace(path, json.dumps(receipt).encode(), content_type="application/json")
    assert "shards 1 changed" in (await load(store, table, dry_run=True)).refusals[0]
    with pytest.raises(RunRefused, match="shards 1 changed since .*; validate again"):
        await load(store, table)
    assert table.inserted == []


@pytest.fixture
def no_tag_runs(monkeypatch: pytest.MonkeyPatch) -> None:
    """No tag run reads this run's text, so cleanup waits for this run's validation alone."""
    for run in list(TAG_RUNS):
        monkeypatch.delitem(TAG_RUNS, run)


@pytest.mark.usefixtures("no_tag_runs")
async def test_a_damaged_validation_report_is_refused() -> None:
    store, table = await a_run(), Table()
    path = PATHS.report("validation-all.json")
    whole = json.loads(store.data(path))
    checks = whole["checks"]
    for damaged in (
        b"{",
        b"[]",
        {**whole, "passed": "yes"},
        {**whole, "passed": 1},
        {**whole, "failures": ["shard 1: rows by text source disagree"]},
        {**whole, "run": "another-run"},
        {**whole, "checks": checks[:-1]},
        {**whole, "checks": [*checks, checks[0]]},
        {**whole, "checks": [*checks[:-1], {**checks[-1], "status": "failed"}]},
        {**whole, "checks": [checks[0], {"shard": 1, "status": "done"}, *checks[2:]]},
        {**whole, "checks": [{**checks[0], "status": "empty"}, *checks[1:]]},
        {
            **whole,
            "checks": [
                {k: v for k, v in checks[0].items() if k != "input_generation"},
                *checks[1:],
            ],
        },
    ):
        data = damaged if isinstance(damaged, bytes) else json.dumps(damaged).encode()
        await store.replace(path, data, content_type="application/json")
        (refusal,) = (await load(store, table, shards="0", dry_run=True)).refusals
        assert "is missing, failed or damaged" in refusal
        with pytest.raises(RunRefused, match="is missing, failed or damaged"):
            await InputCleanup(store).cleanup(CleanupInputs(bucket="curated", run=CONFIG.run))
    emptied = {
        **whole,
        "checks": [
            {"shard": 0, "status": "empty", "input_generation": checks[0]["input_generation"]},
            *checks[1:],
        ],
    }
    await store.replace(path, json.dumps(emptied).encode(), content_type="application/json")
    with pytest.raises(RunRefused, match="shards 0 changed"):
        await load(store, table)
    assert table.inserted == []


async def test_a_dry_run_reports_every_refusal_and_writes_nothing() -> None:
    store, table = await a_run(missing=(2,)), Table(used=1_150 * GIB)
    result = await load(store, table, dry_run=True)
    assert (result.to_load, result.missing, table.inserted) == (3, "2", [])
    unvalidated, full = result.refusals
    assert "does not cover every shard" in unvalidated
    assert "from 77.9% to 81.5%, above 80%" in full


async def test_the_disk_is_checked_before_the_first_and_before_every_shard() -> None:
    store, table = await a_run(), Table(used=1_150 * GIB)
    with pytest.raises(RunRefused, match="above 80%; nothing was loaded"):
        await load(store, table)
    assert table.inserted == []
    table.used, table.grows = 1_000 * GIB, 70 * GIB  # merges, or another load beside this one
    # 1,140 GiB after two shards are within 80%, but not with what merges may still take.
    with pytest.raises(RunRefused, match=r"stopped before shard 2, .* 2 shards were loaded"):
        await load(store, table)
    table.used, table.grows = 919 * GIB, 0
    assert (await load(store, table)).already_loaded == 2
    assert table.inserted == [0, 1, 2, 3]


async def test_the_load_waits_for_old_parts_to_go() -> None:
    store, table = await a_run(), Table(used=1_050 * GIB)
    table.grows, table.freed = 100 * GIB, [0, 0, 100 * GIB, 0, 100 * GIB, 100 * GIB]
    assert (await load(store, table)).to_load == 4
    assert table.inserted == [0, 1, 2, 3]
    assert table.freed == []


async def test_a_run_of_another_dimension_is_refused_before_any_download() -> None:
    table = Table()
    table.values = 384
    # Not even the plan is read from this empty store.
    with pytest.raises(RunRefused, match="vectors of 768 values, but the table holds 384"):
        await load(FakeRunStore(), table)


async def test_papers_of_a_shard_without_text_any_more_are_refused() -> None:
    store, table = await a_run(), Table()
    await load(store, table)
    await put_shard(store, PATHS, 1, {})
    await validate(store)
    assert "shards 1 have no text" in (await load(store, table, dry_run=True)).refusals[0]
    with pytest.raises(RunRefused, match="shards 1 have no text .* delete those rows"):
        await load(store, table)
    # A shard that was not asked for is not looked at.
    assert (await load(store, table, shards="2-3")).already_loaded == 2


async def test_a_loaded_run_needs_no_free_disk() -> None:
    store, table = await a_run(), Table()
    await load(store, table)
    table.used = table.total
    assert (await load(store, table)).refusals == ()


async def test_a_lost_answer_does_not_insert_the_shard_twice() -> None:
    store, table = await a_run(), Table()
    table.lost_answers = 1
    await load(store, table)
    assert table.inserted == [0, 1, 2, 3]


async def test_an_unavailable_table_is_tried_as_often_as_there_are_delays() -> None:
    store, table = await a_run(), Table()
    table.lost_answers, table.loses_rows = 9, True
    with pytest.raises(TableUnavailable):
        await load(store, table)
    assert table.inserted == [0, 0]


async def test_rows_that_do_not_arrive_fail_the_load() -> None:
    store, table = await a_run(), Table()
    table.loses_rows = True
    with pytest.raises(ShardInvalid, match="holds 2 of the 3 papers of shard 0"):
        await load(store, table)


async def test_a_shard_with_fewer_papers_than_loaded_is_refused_before_any_insert() -> None:
    store, table = await a_run(), Table()
    await load(store, table)
    table.inserted.clear()
    await put_shard(store, PATHS, 0, {0: raw_vectors(1)[0]})
    await validate(store)
    dry = await load(store, table, dry_run=True)
    assert "shards 0 have fewer papers than the table holds" in dry.refusals[0]
    with pytest.raises(RunRefused, match="shards 0 have fewer papers .* delete those rows"):
        await load(store, table)
    assert table.inserted == []
    assert (await load(store, table, shards="1-3")).already_loaded == 3


async def test_papers_left_from_an_earlier_version_of_a_shard_fail_the_load() -> None:
    store, table = await a_run(), Table()
    await load(store, table)
    table.inserted.clear()
    # Same count as before, but corpus ID 2 is gone and 3 is new: only the post-insert check sees 2.
    # A lost reply on that insert must not insert the shard a second time before failing.
    await put_shard(
        store, PATHS, 0, {corpusid: raw_vectors(3, 7)[i] for i, corpusid in enumerate((0, 1, 3))}
    )
    await validate(store)
    table.lost_answers = 1
    with pytest.raises(ShardInvalid, match="3 of the 3 papers of shard 0 and 1 of an earlier"):
        await load(store, table)
    assert table.inserted == [0]


@pytest.mark.usefixtures("no_tag_runs")
async def test_cleanup_requires_matching_input_generations_and_consistent_receipts() -> None:
    store, table = await a_run(), Table()
    report_path = PATHS.report("validation-all.json")
    whole = json.loads(store.data(report_path))

    # Older reports without input_generation still work for load-vectors, but cleanup refuses them.
    legacy = {
        **whole,
        "checks": [
            {k: v for k, v in check.items() if k != "input_generation"} for check in whole["checks"]
        ],
    }
    await store.replace(report_path, json.dumps(legacy).encode(), content_type="application/json")
    assert (await load(store, table, dry_run=True)).refusals == ()
    with pytest.raises(RunRefused, match="does not record input generations"):
        await InputCleanup(store).cleanup(CleanupInputs(bucket="curated", run=CONFIG.run))
    assert str(PATHS.input(0)) in store.objects

    # Fresh validation records input generations; replacing an empty shard's input invalidates it.
    await validate(store)
    await put_shard(store, PATHS, 4, {})
    with pytest.raises(RunRefused, match="shards 4 changed since"):
        await InputCleanup(store).cleanup(CleanupInputs(bucket="curated", run=CONFIG.run))
    assert str(PATHS.input(4)) in store.objects

    # Editing a done shard's input receipt counts also invalidates validation before any delete.
    await validate(store)
    receipt_path = PATHS.input_receipt(0)
    receipt = json.loads(store.data(receipt_path))
    receipt["rows_by_text_source"]["title_only"] += 1
    await store.replace(receipt_path, json.dumps(receipt).encode(), content_type="application/json")
    with pytest.raises(RunRefused, match="shards 0 changed since"):
        await InputCleanup(store).cleanup(CleanupInputs(bucket="curated", run=CONFIG.run))
    assert str(PATHS.input(0)) in store.objects

    # Inconsistent input total rows fail both fresh validation and cleanup on empty and done shards.
    await put_shard(store, PATHS, 0, {row: raw_vectors(3, 0)[row] for row in range(3)})
    await validate(store)
    for shard in (0, 4):
        path = PATHS.input_receipt(shard)
        saved = store.data(path)
        broken = json.loads(saved)
        broken["rows"] += 1
        await store.replace(path, json.dumps(broken).encode(), content_type="application/json")
        with pytest.raises(RunRefused, match=f"shards {shard} changed since"):
            await InputCleanup(store).cleanup(CleanupInputs(bucket="curated", run=CONFIG.run))
        checked = await RunValidation(store, clock).validate(
            ValidateRun(bucket="curated", run=CONFIG.run, shards="all", name="check")
        )
        assert not checked.passed
        assert any("input receipt rows disagree" in msg for msg in checked.failures)
        await store.replace(path, saved, content_type="application/json")
    assert str(PATHS.input(0)) in store.objects
    assert str(PATHS.input(4)) in store.objects


def test_the_int8_values_and_scales_are_written_unchanged(tmp_path: Path) -> None:
    raw = raw_vectors(25_000)  # more than one decoded piece
    raw[1, -9:] = 0  # zero bytes at the end must stay
    ids = [WIDTH + 2 * row for row in range(len(raw))]
    source, file = tmp_path / "shard.parquet", tmp_path / "rows.parquet"
    write_shard(source, ids, raw)
    assert write_lookup_rows(source, file, CONFIG, 1) == len(raw)
    shard, rows = pq.read_table(source), pq.read_table(file)  # pyright: ignore[reportUnknownMemberType]
    assert rows.schema.field("vector_int8").type == pa.binary(CONFIG.dim)
    for name in ("corpusid", "text_source", "scale"):
        assert rows.column(name).to_pylist() == shard.column(name).to_pylist()
    stored = np.array(shard.column("vector_int8").to_pylist(), dtype=np.int8)
    packed = cast("list[bytes]", rows.column("vector_int8").to_pylist())
    assert b"".join(packed) == stored.tobytes()


def test_a_shard_that_breaks_its_contract_is_refused(tmp_path: Path) -> None:
    source, file = tmp_path / "shard.parquet", tmp_path / "rows.parquet"
    raw = raw_vectors(2)
    for ids in ([1, 1], [2, 1], [WIDTH - 1, WIDTH]):
        write_shard(source, ids, raw)
        with pytest.raises(ShardInvalid, match="do not ascend within 0 to 99999"):
            write_lookup_rows(source, file, CONFIG, 0)
    late = 2**63 // WIDTH + 1  # beyond int64
    write_shard(source, [late * WIDTH, late * WIDTH + 1], raw)
    assert write_lookup_rows(source, file, CONFIG, late) == 2
    write_shard(source, [1, 2], raw)
    table = pq.read_table(source)  # pyright: ignore[reportUnknownMemberType]
    scale = table.schema.get_field_index("scale")
    for changed, message in (
        (table.replace_schema_metadata({}), "run tag is missing"),
        (table.set_column(scale, "scale", pa.array([1.0, 0.0], pa.float32())), "a scale"),
        (table.drop_columns(["vector_int8"]), "is not a readable"),
    ):
        pq.write_table(changed, source)  # pyright: ignore[reportUnknownMemberType]
        with pytest.raises(ShardInvalid, match=message):
            write_lookup_rows(source, file, CONFIG, 0)
    source.write_bytes(b"garbage")
    with pytest.raises(ShardInvalid, match="is not a readable"):
        write_lookup_rows(source, file, CONFIG, 0)
