"""Diagnostic checkpoints for one Batch attempt. Only counts.json marks a completed run."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import shutil
import signal
import time
import traceback
from collections.abc import Sequence
from contextlib import suppress
from functools import partial
from pathlib import Path
from types import TracebackType
from typing import Self
from uuid import uuid4

from openknowledge_core.duplicates.commands import DetectBatch
from openknowledge_core.duplicates.ports import ExportStore
from openknowledge_core.ingestion.exports import PARQUET, retried

log = logging.getLogger(__name__)

TRACEBACK_CHARS = 20_000


def _memory(name: str) -> int | None:
    try:
        return int((Path("/sys/fs/cgroup") / name).read_text())
    except (ValueError, OSError):
        return None


class DetectionJournal:
    """Persist completed files from the detector thread before it discards them.

    As a context manager it also samples the machine and records how the attempt ended.
    """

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
            "status": "running",
            "events": self._events,
        }
        self._closed = False
        self._peak = 0
        self._lock = asyncio.Lock()
        self._termination: asyncio.Task[None] | None = None

    async def __aenter__(self) -> Self:
        self._heartbeat = asyncio.create_task(self.heartbeat())
        with suppress(NotImplementedError, RuntimeError, ValueError):  # not on the main thread
            self._loop.add_signal_handler(signal.SIGTERM, self._on_sigterm)
        return self

    async def __aexit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        trace: TracebackType | None,
    ) -> None:
        self._closed = True
        with suppress(NotImplementedError, RuntimeError, ValueError):
            self._loop.remove_signal_handler(signal.SIGTERM)
        self._heartbeat.cancel()
        await asyncio.gather(self._heartbeat, return_exceptions=True)
        if self._termination is not None:
            await self._termination
            return
        self._data["status"] = "failed" if error else "completed"
        if error:
            text = "".join(traceback.format_exception(error))
            self._data["error"] = {
                "type": type(error).__name__,
                "message": str(error),
                "traceback": text[-TRACEBACK_CHARS:],
            }
            log.error("Duplicate detection failed\n%s", text)
        try:
            await self.save(str(self._data["status"]))
        except Exception:
            # The run's own outcome matters more than this last journal write.
            log.exception("Could not save the final duplicate progress")

    def _on_sigterm(self) -> None:
        if self._termination is None:
            log.warning("SIGTERM received, saving duplicate progress")
            self._termination = asyncio.create_task(self._terminated())

    async def _terminated(self) -> None:
        """Batch sends SIGTERM before it kills a preempted or overdue task."""
        self._data["status"] = "terminated"
        try:
            async with asyncio.timeout(5):
                await self.save("terminated")
        finally:
            # PID 1 can ignore a re-raised SIGTERM in the Batch container.
            os._exit(128 + signal.SIGTERM)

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
            try:
                obj = await retried(
                    partial(self._store.replace_file, dest, file, content_type=PARQUET),
                    self._delays,
                )
            except Exception:
                log.warning("Duplicate diagnostic upload failed for %s", file.name, exc_info=True)
                event["missing_file"] = file.name
            else:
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
            except Exception:
                log.warning("Duplicate progress write delayed during %s", phase, exc_info=True)

    async def _write(self) -> None:
        dest = self._paths.output("partial", self.attempt, self._file.name)
        self._file.write_text(json.dumps(self._data), encoding="utf-8")
        await retried(
            partial(self._store.replace_file, dest, self._file, content_type="application/json"),
            self._delays,
        )
        log.info(
            "Duplicate progress %s elapsed_s=%s memory_bytes=%s scratch_bytes=%s",
            self._events[-1] if self._events else "starting",
            self._data["elapsed_s"],
            self._data["cgroup_memory_bytes"],
            self._data["scratch_used_bytes"],
        )

    async def heartbeat(self) -> None:
        while True:
            for _ in range(6):
                await asyncio.sleep(5)
                self._sample()
            async with self._lock:
                # A heartbeat failure must neither fail the run nor silence later heartbeats.
                try:
                    await self._write()
                except Exception:
                    log.warning("Duplicate heartbeat upload unavailable", exc_info=True)
