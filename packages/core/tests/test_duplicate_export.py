import asyncio
import json
from datetime import date, timedelta
from pathlib import Path
from uuid import UUID

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from openknowledge_core.duplicates import (
    DATASETS,
    DuplicateInputExport,
    ExportDataset,
    ExportDuplicateInputs,
    ExportRefused,
    KeyRange,
    LiveTable,
)
from openknowledge_core.ingestion.errors import (
    ArchiveConflict,
    IngestionError,
    ParquetInvalid,
    TableUnavailable,
)
from tests.fakes.ports import PRODUCER, FakeApplied, FakeStore, applied_release, clock

BUCKET = "curated"
COMMAND = ExportDuplicateInputs(bucket=BUCKET, export_id="20261206")
# Gaps and both ends, so a part that drops its last key or overlaps the next one shows.
KEYS = [0, 1, 2, 63, 64, 1_000, 4_095, 4_096]
TABLES = ("papers", "paper_xwalk", "paper_abstract_best", "openalex_works")
# What happens to the tables while the parts are written, by a load that kept on running.
CHANGES = {
    "swapped": ("paper_xwalk", LiveTable(UUID(int=9), 5)),
    "written": ("papers", LiveTable(UUID(int=1), 6)),
    "truncated": ("papers", LiveTable(UUID(int=1), 0)),
}


class Source:
    def __init__(
        self,
        keys: dict[str, list[int]],
        *,
        broken: str | None = None,
        chosen: bool = True,
        change: str | None = None,
        flaky: int = 0,
        papers_release: str = "2026-11-24",
        deltas: tuple[str, ...] = (),
    ) -> None:
        self.keys = keys
        self.broken = broken
        self.chosen = chosen  # False: xwalk has rows, but none its query selects
        self.change = change
        self.flaky = flaky  # transient failures before the first part goes through
        self.papers_release = papers_release  # newer than applied: a diff that failed midway
        self.deltas = list(deltas)  # kept delta left by a failed openalex read-table update
        self.live = {name: LiveTable(UUID(int=n), 5) for n, name in enumerate(TABLES, 1)}
        self.writes: list[str] = []

    async def live_tables(self) -> dict[str, LiveTable]:
        return dict(self.live)

    async def running_writes(self) -> list[str]:
        return self.writes

    async def newest_papers_release(self) -> str | None:
        return self.papers_release if self.keys["papers"] else None

    async def pending_deltas(self) -> list[str]:
        return list(self.deltas)

    async def key_bounds(self, dataset: ExportDataset) -> tuple[int, int] | None:
        keys = self.keys[dataset.name]
        return (min(keys), max(keys)) if keys else None

    async def export(self, dataset: ExportDataset, keys: KeyRange, file: Path) -> None:
        if self.flaky:
            self.flaky -= 1
            raise TableUnavailable("ClickHouse query failed (ReadError); rerun")
        if self.change == "still writing":
            self.writes = ["load"]
        elif self.change == "delta left":
            self.deltas = ["read_delta_openalex"]
        elif self.change is not None:
            name, table = CHANGES[self.change]
            self.live[name] = table
        found = [key for key in self.keys[dataset.name] if keys.start <= key < keys.stop]
        if dataset.name == "xwalk" and not self.chosen:
            found = []
        release = self.papers_release if dataset.name == "papers" else None
        keys_out = None if dataset.name == self.broken else found
        await asyncio.to_thread(write, file, keys_out, release)


def write(file: Path, keys: list[int] | None, release: str | None = None) -> None:
    if keys is None:  # a query that broke off after its first bytes
        file.write_bytes(b"PAR1\x15\x00")
        return
    key = pa.array(keys, pa.uint64())  # pyright: ignore[reportUnknownMemberType]
    if release is None:
        table = pa.table({"key": key})  # pyright: ignore[reportUnknownMemberType]
    else:
        released = pa.array([date.fromisoformat(release)] * len(keys), pa.date32())  # pyright: ignore[reportUnknownMemberType]
        table = pa.table({"key": key, "source_release": released})  # pyright: ignore[reportUnknownMemberType]
    pq.write_table(table, file)  # pyright: ignore[reportUnknownMemberType]


RELEASES = {
    "papers": "2026-11-24",
    "paper_xwalk": "2026-11-17",  # a build behind papers
    "paper_xwalk@openalex_works": "2026-11-01",
    "paper_abstract_best": "2026-11-24",
    "paper_abstract_best@openalex_works": "2026-11-01",
    "openalex_works": "2026-11-01",
}


def export(store: FakeStore, source: Source) -> DuplicateInputExport:
    applied = FakeApplied()
    for target, release in RELEASES.items():
        live = source.live[target.partition("@")[0]].uuid
        record = applied_release(target, release, timedelta(days=1))
        applied.records.append(record.model_copy(update={"target_uuid": live}))
    # A staged load that recorded its release, then failed before its copy replaced the table.
    staged = applied_release("paper_xwalk", "2026-12-01", timedelta(hours=1))
    applied.records.append(staged.model_copy(update={"target_uuid": UUID(int=9)}))
    return DuplicateInputExport(
        store=store,
        source=source,
        applied=applied,
        producer=PRODUCER,
        clock=clock,
        retry_delays=(0, 0),
    )


async def test_every_key_lands_in_one_part_and_the_manifest_comes_last() -> None:
    store = FakeStore()
    source = Source({d.name: KEYS for d in DATASETS}, flaky=2)
    result = await export(store, source).export(COMMAND)

    manifest = json.loads(store.data(result.manifest))
    assert (manifest["releases"], manifest["behind_papers"]) == (RELEASES, ["paper_xwalk"])
    for dataset in DATASETS:
        files = manifest["files"][dataset.name]
        read: list[int | None] = []
        for file in files:
            part = pa.BufferReader(store.data(COMMAND.path(file["name"])))
            read += pq.read_table(part)["key"].to_pylist()  # pyright: ignore[reportUnknownMemberType]
        assert read == KEYS
        assert manifest["rows"][dataset.name] == sum(f["rows"] for f in files) == len(KEYS)
    with pytest.raises(ArchiveConflict):
        await export(store, Source({d.name: KEYS for d in DATASETS})).export(COMMAND)


@pytest.mark.parametrize(
    ("source", "error"),
    [
        (Source({d.name: KEYS for d in DATASETS}, broken="xwalk"), ParquetInvalid),
        (Source({d.name: [] if d.name == "abstracts" else KEYS for d in DATASETS}), ExportRefused),
        (Source({d.name: KEYS for d in DATASETS}, chosen=False), ExportRefused),
        (Source({d.name: KEYS for d in DATASETS}, flaky=3), TableUnavailable),
        *(
            (Source({d.name: KEYS for d in DATASETS}, change=change), ExportRefused)
            for change in (*CHANGES, "still writing", "delta left")
        ),
        (Source({d.name: KEYS for d in DATASETS}, papers_release="2026-12-01"), ExportRefused),
        (
            Source({d.name: KEYS for d in DATASETS}, deltas=("read_delta_openalex",)),
            ExportRefused,
        ),
    ],
    ids=[
        "a part broke off",
        "a dataset is empty",
        "a dataset exports no rows",
        "a part failed past its retries",
        "a table was swapped",
        "a table was written",
        "a table block decreased",
        "a write still runs",
        "an openalex delta appeared during export",
        "papers holds an unfinished diff",
        "an openalex delta exists before export",
    ],
)
async def test_an_export_that_cannot_finish_writes_no_manifest(
    source: Source, error: type[IngestionError]
) -> None:
    store = FakeStore()
    with pytest.raises(error):
        await export(store, source).export(COMMAND)
    assert await store.stat(COMMAND.path("manifest.json")) is None
