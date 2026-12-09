"""Exports from ClickHouse to GCS as Parquet: the checks around them and each part's upload.

A part is one query over a key range, streamed to a local file, checked for a whole Parquet
footer, uploaded, then deleted. The guard refuses an export while a load writes, and a part
whose tables were swapped, written or given a new release while it ran.
"""

from __future__ import annotations

import asyncio
import logging
import shutil
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import pyarrow.parquet as pq

from openknowledge_contracts.datasets import ReleaseId
from openknowledge_contracts.manifests import ObjectPath
from openknowledge_core.ingestion.errors import ExportRefused, ParquetInvalid, TransientError
from openknowledge_core.ingestion.models import LiveTable, StoredObject
from openknowledge_core.ingestion.ports import AppliedReleases, ExportGuardSource, PartStore

log = logging.getLogger(__name__)

PARQUET = "application/vnd.apache.parquet"
# Free disk a part may fill; the largest, of papers, is about 0.5 GB.
MIN_FREE_BYTES = 2_000_000_000


@dataclass(frozen=True)
class GuardState:
    """The tables and releases an export started from."""

    live: dict[str, LiveTable]
    releases: dict[str, ReleaseId]


class ExportGuard:
    """Checks one export against loads, for the release targets it reads.

    ``targets`` are applied-release targets such as ``papers`` or
    ``paper_xwalk@openalex_works``; the part before ``@`` names the live table.
    """

    def __init__(
        self,
        source: ExportGuardSource,
        applied: AppliedReleases,
        targets: Sequence[str],
    ) -> None:
        self._source = source
        self._applied = applied
        self._targets = tuple(targets)

    async def start(self) -> GuardState:
        await self._refuse_writes("start")
        live = await self._source.live_tables()
        releases = await self._releases(live)
        # An in-place diff that failed midway leaves newer rows or deletion tombstones
        # under the older receipt; refuse before exporting parts.
        if "papers" in releases:
            newest = await self._source.newest_papers_release()
            if newest is not None and newest > releases["papers"]:
                raise ExportRefused(
                    f"papers holds rows of {newest} past its applied release "
                    f"{releases['papers']}; finish or roll back that load first"
                )
        await self._refuse_deltas()
        return GuardState(live, releases)

    async def finish(self, state: GuardState) -> None:
        """Refuse what was exported since ``start`` if a write ran or a table changed."""
        await self._refuse_writes("end")
        now = await self._source.live_tables()
        changed = [
            name
            for name, table in state.live.items()
            if name not in now or now[name].uuid != table.uuid or now[name].block != table.block
        ]
        if changed or await self._releases(now) != state.releases:
            raise ExportRefused(f"{changed or 'applied'} changed during the export; rerun it")
        await self._refuse_deltas()

    async def _releases(self, live: dict[str, LiveTable]) -> dict[str, ReleaseId]:
        """The release each table holds, from the newest receipt that names its live UUID.

        A staged load that recorded its release and then failed before the swap names
        another UUID, so it is not taken for the table's contents.
        """
        releases: dict[str, ReleaseId] = {}
        for target in self._targets:
            table = live.get(target.partition("@")[0])
            found = None if table is None else await self._applied.latest(target, table.uuid)
            if found is None:
                raise ExportRefused(f"no applied release names the live {target}")
            releases[target] = found.release
        return releases

    async def _refuse_writes(self, when: str) -> None:
        running = await self._source.running_writes()
        if running:
            raise ExportRefused(f"writes ran at the export's {when}: {', '.join(running)}; rerun")

    async def _refuse_deltas(self) -> None:
        deltas = await self._source.pending_deltas()
        if deltas:
            raise ExportRefused(
                f"unfinished read-table update left {', '.join(deltas)}; finish that build first"
            )


@dataclass(frozen=True)
class ExportedPart:
    rows: int
    stored: StoredObject


async def export_part(
    fetch: Callable[[Path], Awaitable[None]],
    store: PartStore,
    path: ObjectPath,
    file: Path,
    *,
    name: str,
    retry_delays: Sequence[float],
) -> ExportedPart:
    """Fetch one part into ``file``, check it, upload it to ``path`` and delete ``file``."""
    if shutil.disk_usage(file.parent).free < MIN_FREE_BYTES:
        raise ExportRefused(f"less than {MIN_FREE_BYTES} bytes free for {name}")
    await retried(partial(fetch, file), retry_delays)
    rows = await asyncio.to_thread(parquet_rows, file, name)
    upload = partial(store.replace_file, path, file, content_type=PARQUET)
    stored = await retried(upload, retry_delays)
    await asyncio.to_thread(file.unlink)
    log.info("exported %s: %d rows, %d bytes", path, rows, stored.size)
    return ExportedPart(rows, stored)


async def retried[T](call: Callable[[], Awaitable[T]], delays: Sequence[float]) -> T:
    """``call`` again after each transient failure, as often as there are delays."""
    for delay in delays:
        try:
            return await call()
        except TransientError as exc:
            log.warning("%s; retrying in %.0f s", exc, delay)
            await asyncio.sleep(delay)
    return await call()


def parquet_rows(file: Path, name: str) -> int:
    """The rows of a whole Parquet file; a query that broke off leaves no footer to read."""
    try:
        return pq.read_metadata(file).num_rows  # pyright: ignore[reportUnknownMemberType]
    except (OSError, ValueError):
        raise ParquetInvalid(f"{name} is not a whole Parquet file; rerun the export") from None
