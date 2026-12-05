import asyncio
import json
from datetime import timedelta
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
)
from openknowledge_core.ingestion.errors import ArchiveConflict, IngestionError, ParquetInvalid
from tests.fakes.ports import PRODUCER, FakeApplied, FakeStore, applied_release, clock

BUCKET = "curated"
COMMAND = ExportDuplicateInputs(bucket=BUCKET, export_id="20261206")
# Gaps and both ends, so a part that drops its last key or overlaps the next one shows.
KEYS = [0, 1, 2, 63, 64, 1_000, 4_095, 4_096]


class Source:
    def __init__(
        self, keys: dict[str, list[int]], *, broken: str | None = None, chosen: bool = True
    ) -> None:
        self.keys = keys
        self.broken = broken
        self.chosen = chosen  # False: xwalk has rows, but none its query selects

    async def table_uuids(self) -> dict[str, UUID]:
        return {"papers": UUID(int=1), "paper_xwalk": UUID(int=2)}

    async def key_bounds(self, dataset: ExportDataset) -> tuple[int, int] | None:
        keys = self.keys[dataset.name]
        return (min(keys), max(keys)) if keys else None

    async def export(self, dataset: ExportDataset, keys: KeyRange, file: Path) -> None:
        found = [key for key in self.keys[dataset.name] if keys.start <= key < keys.stop]
        if dataset.name == "xwalk" and not self.chosen:
            found = []
        await asyncio.to_thread(write, file, None if dataset.name == self.broken else found)


def write(file: Path, keys: list[int] | None) -> None:
    if keys is None:  # a query that broke off after its first bytes
        file.write_bytes(b"PAR1\x15\x00")
        return
    table = pa.table({"key": pa.array(keys, pa.uint64())})  # pyright: ignore[reportUnknownMemberType]
    pq.write_table(table, file)  # pyright: ignore[reportUnknownMemberType]


def export(store: FakeStore, source: Source) -> DuplicateInputExport:
    applied = FakeApplied()
    applied.records.append(applied_release("papers", "2026-11-24", timedelta(days=1)))
    # A staged load that recorded its release, then failed before its copy replaced the table.
    applied.records.append(applied_release("paper_xwalk", "2026-12-01", timedelta(hours=1)))
    return DuplicateInputExport(
        store=store, source=source, applied=applied, producer=PRODUCER, clock=clock
    )


async def test_every_key_lands_in_one_part_and_the_manifest_comes_last() -> None:
    store = FakeStore()
    result = await export(store, Source({d.name: KEYS for d in DATASETS})).export(COMMAND)

    manifest = json.loads(store.data(result.manifest))
    assert manifest["releases"] == {"papers": "2026-11-24"}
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
    ],
    ids=["a part broke off", "a dataset is empty", "a dataset exports no rows"],
)
async def test_an_export_that_cannot_finish_writes_no_manifest(
    source: Source, error: type[IngestionError]
) -> None:
    store = FakeStore()
    with pytest.raises(error):
        await export(store, source).export(COMMAND)
    assert await store.stat(COMMAND.path("manifest.json")) is None
