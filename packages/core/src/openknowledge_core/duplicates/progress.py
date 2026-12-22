"""Diagnostic checkpoints for one Batch attempt. Only counts.json marks a completed run."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import shutil
import time
from collections.abc import Sequence
from contextlib import suppress
from functools import partial
from pathlib import Path
from uuid import uuid4

from openknowledge_core.duplicates.commands import DetectBatch
from openknowledge_core.duplicates.ports import ExportStore
from openknowledge_core.ingestion.errors import TransientError
from openknowledge_core.ingestion.exports import PARQUET, retried

log = logging.getLogger(__name__)


def _memory(name: str) -> int | None:
    try:
        return int((Path("/sys/fs/cgroup") / name).read_text())
    except (ValueError, OSError):
        return None


class DetectionJournal:
    """Persist completed files from the detector thread before it discards them."""

    def __init__(
        self,
        store: ExportStore,
        command: DetectBatch,
        pin: str,
        root: Path,
        delays: Sequence[float],
    ) -> None:
        self.attempt = uuid4().hex
        self._store = store
        self._paths = command.paths
        self._delays = delays
        self._file = root / "progress.json"
        self._started = time.monotonic()
        self._loop = asyncio.get_running_loop()
        self._events: list[dict[str, object]] = []
        self._data: dict[str, object] = {
            "attempt": self.attempt,
            "export_id": command.export_id,
            "manifest_sha256": pin,
            "rule_version": command.rule_version,
            "sample_seed": command.sample_seed,
            "max_papers_parts": command.max_papers_parts,
            "release_ready": False,
            "events": self._events,
        }
        self._closed = False
        self._peak = 0
        self._lock = asyncio.Lock()

    def record(self, phase: str, rows: int | None, file: Path | None) -> None:
        """Called synchronously on the detector thread, never the storage event loop."""
        if self._closed or self._loop.is_closed():
            raise RuntimeError("Detection journal closed")
        asyncio.run_coroutine_threadsafe(self.save(phase, rows, file), self._loop).result()

    def _sample(self) -> None:
        used = shutil.disk_usage(self._file.parent).used
        self._peak = max(used, self._peak)
        self._data.update(
            elapsed_s=round(time.monotonic() - self._started, 3),
            scratch_used_bytes=used,
            scratch_sampled_peak_bytes=self._peak,
            cgroup_memory_bytes=_memory("memory.current"),
            cgroup_peak_bytes=_memory("memory.peak"),
        )

    async def save(self, phase: str, rows: int | None = None, file: Path | None = None) -> None:
        event: dict[str, object] = {"phase": phase, "rows": rows}
        if file:
            dest = self._paths.output("partial", self.attempt, file.name)
            with file.open("rb") as stream:
                digest = await asyncio.to_thread(hashlib.file_digest, stream, "sha256")
            obj = await retried(
                partial(self._store.replace_file, dest, file, content_type=PARQUET), self._delays
            )
            event.update(
                file=file.name,
                sha256=digest.hexdigest(),
                generation=obj.ref.generation,
                size=obj.size,
            )
        async with self._lock:
            self._sample()
            event["elapsed_s"] = self._data["elapsed_s"]
            self._events.append(event)
            try:
                await self._write()
            except TransientError:
                if file:
                    raise
                log.warning("Duplicate progress write delayed during %s", phase)

    async def _write(self) -> None:
        dest = self._paths.output("partial", self.attempt, self._file.name)
        self._file.write_text(json.dumps(self._data), encoding="utf-8")
        await retried(
            partial(self._store.replace_file, dest, self._file, content_type="application/json"),
            self._delays,
        )
        log.info("Duplicate progress %s elapsed_s=%s", self._events[-1], self._data["elapsed_s"])

    async def heartbeat(self) -> None:
        while True:
            for _ in range(6):
                await asyncio.sleep(5)
                self._sample()
            async with self._lock:
                # A transient heartbeat failure must not invalidate a completed checkpoint.
                try:
                    await self._write()
                except TransientError:
                    log.warning("Duplicate heartbeat upload unavailable")

    async def stop(self, task: asyncio.Task[None]) -> None:
        self._closed = True
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task
