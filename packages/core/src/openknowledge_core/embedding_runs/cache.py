"""Vector shards on the local disk: a cache in front of a bucket, and a downloaded copy of one."""

from __future__ import annotations

import asyncio
import hashlib
import os
import re
import tempfile
import threading
import time
from contextlib import suppress
from pathlib import Path

from openknowledge_contracts.manifests import ObjectPath
from openknowledge_core.embedding_runs.threads import finish_in_thread
from openknowledge_core.ingestion.errors import ObjectChanged

_UNSAFE = re.compile(r"[^A-Za-z0-9._-]+")
_SUFFIX = ".shard"
_PARTIAL = ".partial-"
# A partial file this old was left by a process that died while it wrote.
_ABANDONED_SECONDS = 3600.0


class LocalDirShardCache:
    """A ``ShardCache`` of one file per key, evicting the least recently used past ``max_bytes``.

    Keys name the version of a shard, so entries never go stale. The copy of a version that was
    replaced stays until it is evicted, or for good without ``max_bytes``.
    """

    def __init__(self, root: Path, *, max_bytes: int | None = None) -> None:
        if max_bytes is not None and max_bytes < 0:
            raise ValueError("max_bytes cannot be negative")
        self._root = root
        self._max_bytes = max_bytes
        self._evicting = threading.Lock()

    async def get(self, key: str) -> bytes | None:
        return await finish_in_thread(self._get, key)

    async def put(self, key: str, data: bytes) -> None:
        """Store ``data``, unless it alone is over ``max_bytes``."""
        await finish_in_thread(self._put, key, data)

    def _file(self, key: str) -> Path:
        """A readable name; the digest keeps keys apart that look alike once sanitized."""
        digest = hashlib.sha256(key.encode()).hexdigest()[:16]
        return self._root / f"{digest}-{_UNSAFE.sub('-', key)[-100:]}{_SUFFIX}"

    def _get(self, key: str) -> bytes | None:
        file = self._file(key)
        try:
            data = file.read_bytes()
        except FileNotFoundError:
            return None
        with suppress(FileNotFoundError):  # evicted since it was read
            os.utime(file)
        return data

    def _put(self, key: str, data: bytes) -> None:
        if self._max_bytes is not None and len(data) > self._max_bytes:
            return
        self._root.mkdir(parents=True, exist_ok=True)
        handle, name = tempfile.mkstemp(prefix=_PARTIAL, dir=self._root)
        partial, file = Path(name), self._file(key)
        try:
            with os.fdopen(handle, "wb") as sink:
                sink.write(data)
            os.replace(partial, file)
        except BaseException:
            partial.unlink(missing_ok=True)
            raise
        if self._max_bytes is not None:
            self._evict(self._max_bytes, keep=file)

    def _evict(self, max_bytes: int, *, keep: Path) -> None:
        with self._evicting:
            entries: list[tuple[int, int, Path]] = []
            for file in self._root.iterdir():
                with suppress(FileNotFoundError):  # another process evicts here too
                    stat = file.stat()
                    if file.name.startswith(_PARTIAL):
                        if time.time() - stat.st_mtime > _ABANDONED_SECONDS:
                            file.unlink()
                    elif file.suffix == _SUFFIX:
                        entries.append((stat.st_mtime_ns, stat.st_size, file))
            total = sum(size for _, size, _ in entries)
            for _, size, file in sorted(entries):
                if total <= max_bytes:
                    return
                if file != keep:
                    file.unlink(missing_ok=True)
                    total -= size


class LocalFileShardByteSource:
    """A ``ShardByteSource`` over downloaded shards, which needs no credentials.

    ``root`` mirrors the bucket (``embeddings/<run>/vectors/shard-NNNNNN.parquet``) or holds one
    run's shard files directly.
    """

    def __init__(self, root: Path) -> None:
        self._root = root

    async def generation(self, path: ObjectPath) -> int | None:
        """When the file last changed. A copy may keep its old mtime, but never its ctime."""
        return await asyncio.to_thread(self._generation, path)

    async def read_shard(self, path: ObjectPath, generation: int) -> bytes:
        return await finish_in_thread(self._read, path, generation)

    def _files(self, path: ObjectPath) -> tuple[Path, Path]:
        # A wrong root would otherwise look like a run without any vectors.
        if not self._root.is_dir():
            raise NotADirectoryError(f"no shard directory {self._root}")
        return self._root / path.name, self._root / Path(path.name).name

    def _generation(self, path: ObjectPath) -> int | None:
        for file in self._files(path):
            with suppress(FileNotFoundError):
                return file.stat().st_ctime_ns
        return None

    def _read(self, path: ObjectPath, generation: int) -> bytes:
        for file in self._files(path):
            with suppress(FileNotFoundError), file.open("rb") as source:
                data = source.read()
                if os.fstat(source.fileno()).st_ctime_ns == generation:
                    return data
                break
        raise ObjectChanged(f"the local copy of {path} was replaced; rerun to read the new one")
