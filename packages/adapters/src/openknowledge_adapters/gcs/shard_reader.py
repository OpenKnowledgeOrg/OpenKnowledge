"""Whole vector shards from Cloud Storage."""

from __future__ import annotations

from contextlib import aclosing
from io import BytesIO

from openknowledge_contracts.manifests import ObjectPath, ObjectRef
from openknowledge_core.ingestion.errors import IncompleteTransfer
from openknowledge_core.ingestion.ports import ArtifactStore


class GCSShardByteSource:
    """The ``ShardByteSource`` over a store that ``connect`` opened."""

    def __init__(self, store: ArtifactStore) -> None:
        self._store = store

    async def generation(self, path: ObjectPath) -> int | None:
        stored = await self._store.stat(path)
        return None if stored is None else stored.ref.generation

    async def read_shard(self, path: ObjectPath, generation: int) -> bytes:
        stream = await self._store.open_read(ObjectRef(path=path, generation=generation))
        body = BytesIO()  # joining a list of chunks would hold the shard twice
        async with aclosing(stream.chunks) as chunks:
            async for chunk in chunks:
                body.write(chunk)
        data = body.getvalue()
        if len(data) != stream.expected_size:
            raise IncompleteTransfer(
                f"{path} gave {len(data)} of {stream.expected_size} bytes; rerun later"
            )
        return data
