"""GCS orchestration for Batch duplicate detection: read input/, run detector, write output/."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import time
from collections.abc import Sequence
from contextlib import AsyncExitStack, aclosing
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from pydantic import ValidationError

from openknowledge_contracts.manifests import ObjectPath, ObjectRef
from openknowledge_core.duplicates.commands import DetectBatch, DetectResult
from openknowledge_core.duplicates.errors import DetectionRefused
from openknowledge_core.duplicates.models import (
    OUTPUT_PREFIX,
    DetectOptions,
    DetectPaths,
    DetectTelemetry,
    ExportFile,
    ExportManifest,
    select_subset_parts,
)
from openknowledge_core.duplicates.ports import DuplicateDetector, ExportStore
from openknowledge_core.duplicates.progress import DetectionJournal
from openknowledge_core.ingestion.errors import IncompleteTransfer
from openknowledge_core.ingestion.exports import PARQUET, retried
from openknowledge_core.ingestion.service import read_small

log = logging.getLogger(__name__)

MANIFEST_MAX_BYTES = 16 * 1024 * 1024
DOWNLOAD_CONCURRENCY = 4
TASK_RETRY_DELAYS: tuple[float, ...] = (10.0, 30.0, 90.0)
CONTENT_TYPES: dict[str, str] = {
    ".parquet": PARQUET,
    ".json": "application/json",
    ".jsonl": "application/x-ndjson",
    ".tsv": "text/tab-separated-values",
}


class DuplicateBatchDetection:
    """Download an immutable export from GCS, run DuckDB detection, and upload outputs.

    ``duplicates/input/`` is strictly read-only; every upload goes under
    ``duplicates/output/<export_id>/`` with ``counts.json`` written last.
    """

    def __init__(
        self,
        *,
        store: ExportStore,
        detector: DuplicateDetector,
        retry_delays: Sequence[float] = TASK_RETRY_DELAYS,
        download_concurrency: int = DOWNLOAD_CONCURRENCY,
    ) -> None:
        self._store = store
        self._detector = detector
        self._retry_delays = retry_delays
        self._download_concurrency = download_concurrency

    async def run(self, command: DetectBatch) -> DetectResult:
        started = time.perf_counter()
        paths = command.paths
        manifest_path = paths.input("manifest.json")
        manifest_obj = await retried(partial(self._store.stat, manifest_path), self._retry_delays)
        if manifest_obj is None:
            raise DetectionRefused(
                f"{manifest_path} does not exist; finish duplicates-export before detection"
            )
        raw_manifest = await retried(
            partial(read_small, self._store, manifest_obj, MANIFEST_MAX_BYTES),
            self._retry_delays,
        )
        if raw_manifest is None:
            raise DetectionRefused(
                f"{manifest_path} is empty or exceeds {MANIFEST_MAX_BYTES} bytes"
            )
        manifest_sha256 = hashlib.sha256(raw_manifest).hexdigest()
        if (
            command.manifest_sha256 is not None
            and manifest_sha256 != command.manifest_sha256.lower()
        ):
            raise DetectionRefused(
                f"{manifest_path} SHA-256 {manifest_sha256} does not match pin "
                f"{command.manifest_sha256.lower()}"
            )
        try:
            manifest = ExportManifest.model_validate_json(raw_manifest)
        except ValidationError as exc:
            raise DetectionRefused(
                f"{manifest_path} is not a valid ExportManifest: {exc}"
            ) from None
        if manifest.export_id != command.export_id:
            raise DetectionRefused(
                f"{manifest_path} has export_id {manifest.export_id}, expected {command.export_id}"
            )

        counts_dest = self._safe_output_path(paths, "counts.json")
        claim = paths.output("attempt.json")
        for dest in (counts_dest, claim):
            if await retried(partial(self._store.stat, dest), self._retry_delays) is not None:
                raise DetectionRefused(f"{dest} already exists. Choose a fresh --output-tag.")

        selected = (
            select_subset_parts(manifest, command.max_papers_parts)
            if command.max_papers_parts is not None
            else manifest.files
        )
        parts_to_download = [part for parts in selected.values() for part in parts]

        async with AsyncExitStack() as stack:
            root = Path(
                stack.enter_context(
                    TemporaryDirectory(
                        prefix=f"ok-dup-batch-{command.export_id}-",
                        dir=str(command.work_dir) if command.work_dir is not None else None,
                    )
                )
            )
            input_dir = root / "input"
            output_dir = root / "output"
            temp_dir = command.temp_dir or (root / "duckdb_tmp")
            input_dir.mkdir(parents=True, exist_ok=True)
            output_dir.mkdir(parents=True, exist_ok=True)
            if not command.sample_only:
                temp_dir.mkdir(parents=True, exist_ok=True)

            (input_dir / "manifest.json").write_bytes(raw_manifest)
            journal = await stack.enter_async_context(
                DetectionJournal(self._store, command, manifest_sha256, root, self._retry_delays)
            )
            await journal.save("download")
            dl_start = time.perf_counter()
            downloaded_bytes = await self._download_parts(parts_to_download, paths, input_dir)
            download_seconds = round(time.perf_counter() - dl_start, 3)

            options = DetectOptions(
                input_dir=input_dir,
                output_dir=None if command.sample_only else output_dir,
                check_sample=command.sample_only,
                build_id=int(command.export_id),
                manifest_sha256=manifest_sha256,
                rule_version=command.rule_version,
                memory_limit=command.memory_limit,
                python_memory_budget=command.python_memory_budget,
                threads=command.threads,
                stage_workers=command.stage_workers,
                temp_dir=None if command.sample_only else temp_dir,
                sample_seed=command.sample_seed,
                max_papers_parts=command.max_papers_parts,
                progress=journal.record,
            )
            result = await self._detector.detect(options)
            await journal.save("upload", result.scored_pairs)

            upload_start = time.perf_counter()
            uploaded_names: list[str] = []
            uploaded_bytes = 0
            # Competing attempts can write only their own checkpoints. Claim the final
            # paths once, after detection, so preemption during compute remains retryable.
            receipt = json.dumps(
                {"attempt": journal.attempt, "manifest_sha256": manifest_sha256}
            ).encode()
            created = await retried(
                partial(self._store.create, claim, receipt, content_type="application/json"),
                self._retry_delays,
            )
            if created is None:
                # A retry after a lost response can find our own successful create.
                existing = await retried(partial(self._store.stat, claim), self._retry_delays)
                if (
                    existing is None
                    or await retried(
                        partial(read_small, self._store, existing, len(receipt)), self._retry_delays
                    )
                    != receipt
                ):
                    raise DetectionRefused(
                        f"Output already claimed at {claim}. Choose a fresh --output-tag."
                    )
            if await retried(partial(self._store.stat, counts_dest), self._retry_delays):
                raise DetectionRefused(
                    f"{counts_dest} already exists. Choose a fresh --output-tag."
                )

            if command.sample_only:
                sample_counts_path = output_dir / "counts.json"
                phases = {
                    "download": download_seconds,
                    **result.telemetry.phases_seconds,
                    "upload": 0.0,
                }
                telemetry = result.telemetry.model_copy(
                    update={
                        "phases_seconds": phases,
                        "downloaded_parts": len(parts_to_download),
                        "downloaded_bytes": downloaded_bytes,
                    }
                )
                payload = {
                    "export_id": result.export_id,
                    "rule_version": result.rule_version,
                    "check_sample": True,
                    "attempt": journal.attempt,
                    "release_ready": False,
                    "papers": result.papers,
                    "scored_pairs": result.scored_pairs,
                    "filtered_lsh_non_matches": result.filtered_lsh_non_matches,
                    "telemetry": telemetry.model_dump(mode="json"),
                }
                sample_counts_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
                await retried(
                    partial(
                        self._store.replace_file,
                        counts_dest,
                        sample_counts_path,
                        content_type="application/json",
                    ),
                    self._retry_delays,
                )
                uploaded_bytes += sample_counts_path.stat().st_size
                uploaded_names.append(counts_dest.name)
                upload_seconds = round(time.perf_counter() - upload_start, 3)
            else:
                local_files = sorted(
                    p for p in output_dir.iterdir() if p.is_file() and p.name != "counts.json"
                )
                for local_file in local_files:
                    dest = self._safe_output_path(paths, local_file.name)
                    content_type = CONTENT_TYPES.get(local_file.suffix, "application/octet-stream")
                    await retried(
                        partial(
                            self._store.replace_file,
                            dest,
                            local_file,
                            content_type=content_type,
                        ),
                        self._retry_delays,
                    )
                    uploaded_bytes += local_file.stat().st_size
                    uploaded_names.append(dest.name)

                upload_seconds = round(time.perf_counter() - upload_start, 3)
                counts_file = output_dir / "counts.json"
                counts_data: dict[str, Any] = json.loads(counts_file.read_text(encoding="utf-8"))
                total_wall = round(time.perf_counter() - started, 3)
                phases = {
                    "download": download_seconds,
                    **result.telemetry.phases_seconds,
                    "upload": upload_seconds,
                    "total": total_wall,
                }
                telemetry = result.telemetry.model_copy(
                    update={
                        "phases_seconds": phases,
                        "downloaded_parts": len(parts_to_download),
                        "downloaded_bytes": downloaded_bytes,
                        "uploaded_files": len(uploaded_names) + 1,
                        "uploaded_bytes": uploaded_bytes,
                    }
                )
                counts_data["attempt"] = journal.attempt
                counts_data["telemetry"] = telemetry.model_dump(mode="json")
                counts_file.write_text(json.dumps(counts_data, indent=2), encoding="utf-8")

                await retried(
                    partial(
                        self._store.replace_file,
                        counts_dest,
                        counts_file,
                        content_type="application/json",
                    ),
                    self._retry_delays,
                )
                uploaded_bytes += counts_file.stat().st_size
                uploaded_names.append(counts_dest.name)

            total_seconds = round(time.perf_counter() - started, 3)
            final_phases = {
                "download": download_seconds,
                **result.telemetry.phases_seconds,
                "upload": upload_seconds,
                "total": total_seconds,
            }
            final_telemetry: DetectTelemetry = result.telemetry.model_copy(
                update={
                    "phases_seconds": final_phases,
                    "downloaded_parts": len(parts_to_download),
                    "downloaded_bytes": downloaded_bytes,
                    "uploaded_files": len(uploaded_names),
                    "uploaded_bytes": uploaded_bytes,
                }
            )
            return result.model_copy(
                update={
                    "wall_seconds": total_seconds,
                    "output_dir": None,
                    "uploaded": tuple(uploaded_names),
                    "counts_object": counts_dest,
                    "telemetry": final_telemetry,
                }
            )

    def _safe_output_path(self, paths: DetectPaths, name: str) -> ObjectPath:
        dest = paths.output(name)
        expected_prefix = (
            f"{OUTPUT_PREFIX}/{paths.export_id}/{paths.output_tag}/"
            if paths.output_tag is not None
            else f"{OUTPUT_PREFIX}/{paths.export_id}/"
        )
        if not dest.name.startswith(expected_prefix):
            raise DetectionRefused(f"Refusing to write outside {expected_prefix}: {dest}")
        return dest

    async def _download_parts(
        self,
        parts: Sequence[ExportFile],
        paths: DetectPaths,
        input_dir: Path,
    ) -> int:
        gate = asyncio.Semaphore(self._download_concurrency)

        async def _one(part: ExportFile) -> int:
            async with gate:
                return await retried(
                    partial(
                        self._download_part, part, paths.input(part.name), input_dir / part.name
                    ),
                    self._retry_delays,
                )

        sizes = await asyncio.gather(*(_one(part) for part in parts))
        return sum(sizes)

    async def _download_part(self, part: ExportFile, src: ObjectPath, dest: Path) -> int:
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(".parquet.part")
        ref = ObjectRef(path=src, generation=part.generation)
        stream = await self._store.open_read(ref)
        written = 0
        try:
            with tmp.open("wb") as fh:
                async with aclosing(stream.chunks) as chunks:
                    async for chunk in chunks:
                        if chunk:
                            fh.write(chunk)
                            written += len(chunk)
            if written != part.size:
                raise IncompleteTransfer(
                    f"{src} ended after {written} bytes, manifest expects {part.size}"
                )
            tmp.replace(dest)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
        return written
