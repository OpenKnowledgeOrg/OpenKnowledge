"""Every paper's embedding of one run, as the run's int8 values and scale, read by corpus ID."""

from __future__ import annotations

import base64
from collections.abc import AsyncGenerator, Sequence
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from openknowledge_adapters.clickhouse.client import ClickHouseClient
from openknowledge_core.embedding_runs.errors import ShardInvalid, VectorStoreInvalid
from openknowledge_core.embedding_runs.models import DiskSpace
from openknowledge_core.ingestion.errors import TableAccessDenied

TABLE = "paper_vectors"
DIM = 768
"""The table's ``FixedString`` length; a model of another dimension needs its own table."""
# input() refuses FixedString(768) without a setting, so the bytes come in as String.
# The limits keep a shard in one block and so in one part, which is what makes the insert all or
# nothing; ClickHouse's own would start a second part at 256 MiB.
INSERT = (
    "INSERT INTO paper_vectors "
    "(corpusid, run, text_source, vector_int8, scale, source_generation) "
    "SETTINGS min_insert_block_size_rows = 1000000000, min_insert_block_size_bytes = 0 "
    "SELECT corpusid, {run:String}, text_source, vector_int8, scale, {generation:UInt64} "
    "FROM input('corpusid UInt64, text_source String, vector_int8 String, scale Float32') "
    "FORMAT Parquet"
)
# The IDs go into the URL, which httpx caps at 64 KiB; a UInt64 takes up to 21 bytes there.
FETCH_CHUNK = 2_000
# The latest load of each paper, or of two in the same millisecond the later version of its shard.
# This reads less than FINAL, which also reads the neighbours of each paper from every part that
# overlaps it. JSON cannot carry raw bytes, hence base64.
FETCH = (
    "SELECT corpusid, base64Encode(vector_int8) AS vector, scale FROM paper_vectors "
    "WHERE run = {run:String} AND corpusid IN {ids:Array(UInt64)} "
    "ORDER BY corpusid, loaded_at DESC, source_generation DESC LIMIT 1 BY corpusid"
)
# Only key columns are read here, and FINAL merges just the parts that overlap.
COUNTS = (
    "SELECT intDiv(corpusid, {width:UInt64}) AS shard, source_generation AS generation, "
    "count() AS papers FROM paper_vectors FINAL WHERE run = {run:String} "
    "AND corpusid >= {start:UInt64} AND corpusid < {stop:UInt64} GROUP BY shard, generation"
)
# Parts that a merge replaced count as used until ClickHouse removes them, and unreserved_space
# leaves out what running merges will still write.
DISK = "SELECT total_space, unreserved_space FROM system.disks WHERE name = 'default'"
_CHUNK = 1024 * 1024


class ClickHousePaperVectors:
    """The rows of one run in ``paper_vectors``, to load and to look up."""

    def __init__(self, client: ClickHouseClient, run: str) -> None:
        self._client = client
        self._run = run

    async def dim(self) -> int:
        return DIM

    async def disk(self) -> DiskSpace:
        try:
            (row,) = await self._client.rows(DISK)
        except TableAccessDenied:
            raise TableAccessDenied(
                "the vector load checks the disk first; grant SELECT ON system.disks"
            ) from None
        total = int(row["total_space"])
        return DiskSpace(total=total, used=total - int(row["unreserved_space"]))

    async def papers(self, width: int, shards: range) -> dict[int, dict[int, int]]:
        found: dict[int, dict[int, int]] = {}
        bounds = {"start": str(shards.start * width), "stop": str(shards.stop * width)}
        for row in await self._client.rows(COUNTS, run=self._run, width=str(width), **bounds):
            by_generation = found.setdefault(int(row["shard"]), {})
            by_generation[int(row["generation"])] = int(row["papers"])
        return found

    async def insert(self, file: Path, generation: int) -> int:
        # Checked here, as ClickHouse would pad a shorter vector with zeros. A throwIf in the
        # insert can also surface as "Cancelled", which looks worth a retry.
        _check(file)
        return await self._client.written(
            INSERT, data=_chunks(file), run=self._run, generation=str(generation)
        )

    async def fetch_int8_rows(self, corpusids: Sequence[int]) -> Sequence[tuple[int, bytes, float]]:
        found: list[tuple[int, bytes, float]] = []
        for start in range(0, len(corpusids), FETCH_CHUNK):
            chunk = corpusids[start : start + FETCH_CHUNK]
            ids = "[" + ",".join(str(int(corpusid)) for corpusid in chunk) + "]"
            for row in await self._client.rows(FETCH, run=self._run, ids=ids):
                found.append((int(row["corpusid"]), _bytes(row), _scale(row)))
        return found


async def _chunks(file: Path) -> AsyncGenerator[bytes]:
    with file.open("rb") as source:
        while chunk := source.read(_CHUNK):
            yield chunk


def _check(file: Path) -> None:
    try:
        held = pq.read_schema(file).field("vector_int8").type  # pyright: ignore[reportUnknownMemberType]
    except (OSError, ValueError, KeyError, pa.ArrowException) as exc:
        raise ShardInvalid(f"{file.name} is not a Parquet file of {TABLE} rows: {exc}") from None
    if held != pa.binary(DIM):
        raise ShardInvalid(f"the vectors in {file.name} are {held}, not {DIM} bytes each")


def _scale(row: dict[str, object]) -> float:
    scale = row["scale"]
    if not isinstance(scale, int | float):  # JSON gives null for NaN and infinity
        raise VectorStoreInvalid(f"ClickHouse gave no finite scale for corpus ID {row['corpusid']}")
    return float(scale)


def _bytes(row: dict[str, object]) -> bytes:
    try:
        values = base64.b64decode(str(row["vector"]), validate=True)
    except ValueError:
        values = b""
    if len(values) != DIM:
        raise VectorStoreInvalid(
            f"ClickHouse gave no {DIM}-byte vector for corpus ID {row['corpusid']}"
        )
    return values
