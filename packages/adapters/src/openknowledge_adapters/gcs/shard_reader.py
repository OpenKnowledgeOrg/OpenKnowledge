"""Whole vector shards from Cloud Storage."""

from __future__ import annotations

from contextlib import aclosing
from io import BytesIO

from openknowledge_contracts.manifests import ObjectPath
from openknowledge_core.ingestion.errors import IncompleteTransfer
from openknowledge_core.ingestion.ports import ArtifactStore


class GCSShardByteSource:
    """The ``ShardByteSource`` over a store that ``connect`` opened."""

    def __init__(self, store: ArtifactStore) -> None:
        self._store = store

    async def read_shard(self, path: ObjectPath) -> bytes | None:
        """The object's current generation; ObjectChanged if it is replaced while being read."""
        stored = await self._store.stat(path)
        if stored is None:
            return None
        stream = await self._store.open_read(stored.ref)
        body = BytesIO()  # joining a list of chunks would hold the shard twice
        async with aclosing(stream.chunks) as chunks:
            async for chunk in chunks:
                body.write(chunk)
        data = body.getvalue()
        if len(data) != stored.size:
            raise IncompleteTransfer(f"{path} gave {len(data)} of {stored.size} bytes; rerun later")
        return data
