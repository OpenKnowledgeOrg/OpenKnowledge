"""Load an embedding run's int8 vectors into the table that serves lookups by corpus ID.

The table itself says what is loaded: every row carries the generation of the shard object it
came from. So a rerun skips the shards that are whole and loads the others again, and a load that
broke off anywhere needs no cleanup.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Sequence
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

from openknowledge_core.embedding_runs.commands import LoadVectors, LoadVectorsResult
from openknowledge_core.embedding_runs.errors import RunRefused, ShardInvalid
from openknowledge_core.embedding_runs.models import (
    DiskSpace,
    VectorReceipt,
    compact,
    select_shards,
)
from openknowledge_core.embedding_runs.ports import PaperVectorTable, RunStore
from openknowledge_core.embedding_runs.service import (
    RunDocuments,
    ShardState,
    download,
    require_validated,
)
from openknowledge_core.embedding_runs.shards import write_lookup_rows
from openknowledge_core.ingestion.exports import retried

log = logging.getLogger(__name__)

GIB = 2**30
ROW_OVERHEAD_BYTES = 22
"""On disk beside a paper's int8 values; 6 to 10 were measured for paper_vectors."""
MERGE_HEADROOM = 54 * GIB
"""32 GiB for 32 merges at once, ClickHouse's default limit, of 1 GiB, the most the table lets one
write, and 22 GiB for parts that merges replaced: what the disk can write until they are gone."""


class VectorLoad:
    def __init__(
        self,
        store: RunStore,
        table: PaperVectorTable,
        *,
        retry_delays: Sequence[float] = (30.0, 120.0),
        room_delays: Sequence[float] = (30.0,) * 60,
    ) -> None:
        self._store = store
        self._table = table
        self._delays = retry_delays
        self._room_delays = room_delays

    async def load(self, command: LoadVectors) -> LoadVectorsResult:
        """Insert each selected shard the table does not hold yet, in ascending ID order.

        Refuses before the first insert unless a validation of the whole run has passed and the
        selected shards are still the ones it checked, if the table holds papers of a shard that
        has none any more or holds more papers than a shard's current receipt, or if the disk
        would pass ``max_disk_share``. The disk is checked again before every shard, as other
        loads and merges use it too, and the load waits there for merges to finish and their old
        parts to go. A dry run only reports, with what would be refused in ``refusals``.
        """
        dim = await self._table.dim()
        if command.config.dim != dim:
            raise RunRefused(
                f"run {command.run} has vectors of {command.config.dim} values, but the table "
                f"holds {dim}; another dimension needs a table of its own"
            )
        documents = RunDocuments(self._store, command, self._delays)
        plan = await documents.plan()
        lock = await documents.lock()
        selected = select_shards(command.shards, plan.shards, plan.pilot)
        states = await documents.states(selected, None if lock is None else lock.image_digest)
        absent = tuple(state.shard for state in states if state.status not in ("done", "empty"))
        receipts = [
            state.vectors
            for state in states
            if state.status == "done" and state.vectors is not None
        ]
        span = range(min(selected), max(selected) + 1) if selected else range(0)
        held = await self._held(command, span)
        emptied = tuple(
            state.shard for state in states if state.status == "empty" and state.shard in held
        )
        shrunk = tuple(
            receipt.shard
            for receipt in receipts
            if sum(held.get(receipt.shard, {}).values()) > receipt.rows
        )
        todo = [receipt for receipt in receipts if held.get(receipt.shard, {}) != _whole(receipt)]
        disk = await self._disk()
        rows = sum(receipt.rows for receipt in todo)
        needed = rows * _row_bytes(command) + MERGE_HEADROOM if todo else 0
        result = LoadVectorsResult(
            dry_run=command.dry_run,
            selected=len(selected),
            already_loaded=len(receipts) - len(todo),
            to_load=len(todo),
            to_load_rows=rows,
            missing=compact(absent),
            disk_share_before=disk.used / disk.total,
            disk_share_at_most=(disk.used + needed) / disk.total,
            refusals=(
                *await self._unvalidated(command, plan.shards, states),
                *_emptied(emptied),
                *_shrunk(shrunk),
                *_too_full(command, disk, rows, needed),
            ),
        )
        if command.dry_run:
            return result
        if result.refusals:
            raise RunRefused("; ".join(result.refusals) + "; nothing was loaded")
        with TemporaryDirectory() as scratch:
            for count, receipt in enumerate(todo):
                await self._require_room(command, receipt, count)
                await retried(
                    partial(self._load_shard, command, receipt, Path(scratch)), self._delays
                )
                log.info("loaded shard %d, %d of %d", receipt.shard, count + 1, len(todo))
        if todo:
            held = await self._held(command, span)
            for receipt in receipts:
                _require_whole(receipt, held.get(receipt.shard, {}))
        return result

    async def _unvalidated(
        self, command: LoadVectors, shards: int, states: Sequence[ShardState]
    ) -> tuple[str, ...]:
        check = partial(require_validated, self._store, command, command.validation, shards, states)
        try:
            await retried(check, self._delays)
        except RunRefused as exc:
            return (str(exc),)
        return ()

    async def _held(self, command: LoadVectors, shards: range) -> dict[int, dict[int, int]]:
        return await retried(
            partial(self._table.papers, command.config.shard_width, shards), self._delays
        )

    async def _disk(self) -> DiskSpace:
        return await retried(self._table.disk, self._delays)

    async def _require_room(self, command: LoadVectors, receipt: VectorReceipt, done: int) -> None:
        """Room for the shard and for whatever merges start before the next check."""
        needed = receipt.rows * _row_bytes(command) + MERGE_HEADROOM
        share = 0.0
        for delay in (0.0, *self._room_delays):
            if delay:
                log.info(
                    "waiting before shard %d: with it and merges the disk could reach %.1f%%",
                    receipt.shard,
                    share * 100,
                )
            await asyncio.sleep(delay)
            disk = await self._disk()
            share = (disk.used + needed) / disk.total
            if share <= command.max_disk_share:
                return
        raise RunRefused(
            f"stopped before shard {receipt.shard}, as the disk could reach {share:.1%} with it "
            f"and merges, above {command.max_disk_share:.0%}, and waiting did not help; {done} "
            "shards were loaded and stay. Free some space and rerun"
        )

    async def _load_shard(
        self, command: LoadVectors, receipt: VectorReceipt, scratch: Path
    ) -> None:
        """One insert, then a count. A retry counts first, as a lost answer may hide a success."""
        shard = receipt.shard
        one = range(shard, shard + 1)
        width = command.config.shard_width
        current = (await self._table.papers(width, one)).get(shard, {})
        if current == _whole(receipt):
            return
        if sum(current.values()) > receipt.rows:
            _require_whole(receipt, current)
        source, rows = scratch / "shard.parquet", scratch / "rows.parquet"
        await download(self._store, command.paths.vectors(shard), receipt.vectors, source)
        written = await asyncio.to_thread(write_lookup_rows, source, rows, command.config, shard)
        if written != receipt.rows:
            raise ShardInvalid(
                f"shard {shard} has {written} rows, but its receipt says {receipt.rows}"
            )
        await self._table.insert(rows, receipt.vectors.generation)
        _require_whole(receipt, (await self._table.papers(width, one)).get(shard, {}))


def _row_bytes(command: LoadVectors) -> int:
    return command.config.dim + ROW_OVERHEAD_BYTES


def _whole(receipt: VectorReceipt) -> dict[int, int]:
    """What the table holds of a shard once it is loaded: papers by object generation."""
    return {receipt.vectors.generation: receipt.rows} if receipt.rows else {}


def _require_whole(receipt: VectorReceipt, found: dict[int, int]) -> None:
    if found == _whole(receipt):
        return
    generation = receipt.vectors.generation
    others = sum(found.values()) - found.get(generation, 0)
    raise ShardInvalid(
        f"the table holds {found.get(generation, 0)} of the {receipt.rows} papers of shard "
        f"{receipt.shard}"
        + (f" and {others} of an earlier version of it; delete those rows" if others else "")
    )


def _emptied(shards: tuple[int, ...]) -> tuple[str, ...]:
    if not shards:
        return ()
    return (
        f"shards {compact(shards)} have no text to embed any more, but the table still holds "
        "papers of them, which lookups would return; delete those rows",
    )


def _shrunk(shards: tuple[int, ...]) -> tuple[str, ...]:
    if not shards:
        return ()
    return (
        f"shards {compact(shards)} have fewer papers than the table holds, so lookups would keep "
        "returning removed ones; delete those rows",
    )


def _too_full(command: LoadVectors, disk: DiskSpace, rows: int, needed: int) -> tuple[str, ...]:
    share = (disk.used + needed) / disk.total
    if not needed or share <= command.max_disk_share:
        return ()
    size = rows * _row_bytes(command) / GIB
    return (
        f"{rows:,} rows take about {size:.0f} GiB and their merges up to "
        f"{MERGE_HEADROOM / GIB:.0f} GiB more, which would fill the disk from "
        f"{disk.used / disk.total:.1%} to {share:.1%}, above {command.max_disk_share:.0%}",
    )
