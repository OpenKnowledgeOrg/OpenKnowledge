"""Plan, export, embed, report, validate and clean up an embedding run.

Every step skips what a valid receipt already covers, so a pilot's shards are never redone
when the same commands run again with ``--shards all``.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import time
from collections.abc import Callable, Sequence
from contextlib import aclosing
from dataclasses import dataclass
from datetime import datetime
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import cast

import numpy as np
from pydantic import BaseModel, ValidationError

from openknowledge_contracts.manifests import ImageDigest, ObjectPath, ObjectRef, Producer
from openknowledge_core.embedding_runs.commands import (
    CleanupInputs,
    CleanupResult,
    EmbedResult,
    EmbedShard,
    EmbedShardResult,
    EmbedShards,
    ExportInputs,
    ExportResult,
    PlanResult,
    PlanRun,
    ReportResult,
    ReportRun,
    RunCommand,
    ValidateResult,
    ValidateRun,
)
from openknowledge_core.embedding_runs.errors import EncoderUnavailable, RunRefused, ShardInvalid
from openknowledge_core.embedding_runs.models import (
    TEXT_SOURCES,
    EmbedJob,
    InputReceipt,
    ObjectBinding,
    RunConfig,
    RunLock,
    ShardMetrics,
    ShardPlan,
    SourceMetrics,
    TextSource,
    VectorReceipt,
    pilot_shards,
    select_shards,
)
from openknowledge_core.embedding_runs.ports import EmbedJobs, InputSource, RunStore, TextEncoder
from openknowledge_core.embedding_runs.shards import (
    ShardText,
    batches,
    read_text,
    vector_table,
    write_vectors,
)
from openknowledge_core.embedding_runs.validation import ShardCheck, check_shard
from openknowledge_core.ingestion.errors import ArchiveConflict
from openknowledge_core.ingestion.exports import ExportGuard, export_part, retried
from openknowledge_core.ingestion.models import StoredObject
from openknowledge_core.ingestion.ports import AppliedReleases
from openknowledge_core.ingestion.service import read_small

log = logging.getLogger(__name__)

JSON = "application/json"
MARKDOWN = "text/markdown"
PARQUET = "application/vnd.apache.parquet"
DOCUMENT_LIMIT = 16_000_000
# What the input query reads, as applied-release targets.
RELEASE_TARGETS = (
    "papers",
    "paper_xwalk",
    "paper_xwalk@openalex_works",
    "paper_abstract_best",
    "paper_abstract_best@openalex_works",
)


@dataclass(frozen=True)
class JobLimits:
    """What one Batch task may use: the caps behind ``--max-vm-hours``."""

    max_run_seconds: int
    attempts: int
    """The first attempt plus the retries after preemptions."""
    boot_hours: float = 0.1
    """Assumed per VM start, which ``maxRunDuration`` does not count."""

    def worst_vm_hours(self, tasks: int) -> float:
        return tasks * self.attempts * (self.max_run_seconds / 3600 + self.boot_hours)


async def read_document[D: BaseModel](
    store: RunStore, path: ObjectPath, kind: type[D]
) -> tuple[D, StoredObject] | None:
    """The document at ``path`` and its object, or None if there is none."""
    stored = await store.stat(path)
    if stored is None:
        return None
    data = await read_small(store, stored, DOCUMENT_LIMIT)
    try:
        return kind.model_validate_json(data or b""), stored
    except ValidationError as exc:
        raise ShardInvalid(f"{path} is not a valid {kind.__name__}: {exc}") from None


def _binding(stored: StoredObject) -> ObjectBinding:
    return ObjectBinding(generation=stored.ref.generation, size=stored.size, crc32c=stored.crc32c)


def _same(stored: StoredObject | None, binding: ObjectBinding) -> bool:
    return stored is not None and _binding(stored) == binding


class RunDocuments:
    """Reads a run's plan and receipts and holds them to its config."""

    def __init__(self, store: RunStore, command: RunCommand) -> None:
        self.store = store
        self.config = command.config
        self.paths = command.paths

    def own[D: InputReceipt | VectorReceipt | ShardPlan | RunLock](self, document: D) -> D:
        if document.run != self.config.run or document.config_sha256 != self.config.sha256:
            raise RunRefused(
                f"a document of run {document.run} has config {document.config_sha256[:12]}, "
                f"not this code's {self.config.sha256[:12]}; a changed config needs a new run"
            )
        return document

    async def plan(self) -> ShardPlan:
        found = await read_document(self.store, self.paths.plan, ShardPlan)
        if found is None:
            raise RunRefused(f"{self.paths.plan} is missing; run okp embeddings plan first")
        return self.own(found[0])

    async def lock(self) -> RunLock | None:
        found = await read_document(self.store, self.paths.lock, RunLock)
        return None if found is None else self.own(found[0])

    async def input(self, shard: int, *, present: bool = True) -> InputReceipt | None:
        """The shard's input receipt; with ``present``, only while its object is unchanged.

        Reports and validation read receipts only, so they still work once the inputs are
        cleaned up.
        """
        found = await read_document(self.store, self.paths.input_receipt(shard), InputReceipt)
        if found is None:
            return None
        receipt = self.own(found[0])
        if present and not _same(await self.store.stat(self.paths.input(shard)), receipt.input):
            return None
        return receipt

    async def vectors(
        self, shard: int, source: InputReceipt, image: ImageDigest | None
    ) -> VectorReceipt | None:
        """The shard's vector receipt if it is of this input, this image and still current."""
        found = await read_document(self.store, self.paths.vector_receipt(shard), VectorReceipt)
        if found is None:
            return None
        receipt = self.own(found[0])
        if image is not None and receipt.image_digest != image:
            raise RunRefused(
                f"shard {shard} was embedded with {receipt.image_digest}, not the run's {image}"
            )
        if receipt.input != source.input:
            return None
        if not _same(await self.store.stat(self.paths.vectors(shard)), receipt.vectors):
            return None
        return receipt

    async def write(self, path: ObjectPath, document: BaseModel) -> None:
        data = document.model_dump_json(indent=2).encode()
        await self.store.replace(path, data, content_type=JSON)


class RunPlanner:
    def __init__(
        self,
        store: RunStore,
        source: InputSource,
        producer: Producer,
        clock: Callable[[], datetime],
    ) -> None:
        self._store = store
        self._source = source
        self._producer = producer
        self._clock = clock

    async def plan(self, command: PlanRun) -> PlanResult:
        """Write the plan once; a second call returns it if it has the same config."""
        documents = RunDocuments(self._store, command)
        config = command.config
        found = await read_document(self._store, command.paths.plan, ShardPlan)
        if found is not None:
            plan = documents.own(found[0])
        else:
            highest, papers = await self._source.shard_papers(config.shard_width)
            shards = highest // config.shard_width + 1
            plan = ShardPlan(
                run=config.run,
                config_sha256=config.sha256,
                config=config,
                max_corpusid=highest,
                shards=shards,
                papers={shard: count for shard, count in sorted(papers.items()) if count},
                pilot=pilot_shards(config, shards),
                planned_at=self._clock(),
                producer=self._producer,
            )
            data = plan.model_dump_json(indent=2).encode()
            if await self._store.create(command.paths.plan, data, content_type=JSON) is None:
                raise ArchiveConflict(f"{command.paths.plan} appeared meanwhile; rerun plan")
        return PlanResult(
            plan=command.paths.plan,
            shards=plan.shards,
            pilot=plan.pilot,
            papers=plan.total,
            pilot_papers=sum(plan.papers.get(shard, 0) for shard in plan.pilot),
        )


class InputExport:
    """Export each selected shard's text that has no valid input receipt yet."""

    def __init__(
        self,
        *,
        store: RunStore,
        source: InputSource,
        applied: AppliedReleases,
        producer: Producer,
        clock: Callable[[], datetime],
        retry_delays: Sequence[float] = (30.0, 120.0),
    ) -> None:
        self._store = store
        self._source = source
        self._guard = ExportGuard(source, applied, RELEASE_TARGETS)
        self._producer = producer
        self._clock = clock
        self._retry_delays = retry_delays

    async def export(self, command: ExportInputs) -> ExportResult:
        """One check of the database first, and one after each shard before its receipt.

        A shard whose tables changed while it was read gets no receipt; a rerun exports it again.
        """
        documents = RunDocuments(self._store, command)
        config = command.config
        plan = await documents.plan()
        selected = select_shards(command.shards, plan.shards, plan.pilot)
        todo = [shard for shard in selected if await documents.input(shard) is None]
        query_sha = hashlib.sha256((await self._source.input_query()).encode()).hexdigest()
        exported: list[int] = []
        rows = 0
        if todo:
            state = await self._guard.start()
            with TemporaryDirectory() as scratch:
                file = Path(scratch) / "shard.parquet"
                for shard in todo:
                    start = shard * config.shard_width
                    stop = start + config.shard_width
                    counted: list[ShardText] = []
                    name = f"shard {shard}"
                    part = await export_part(
                        partial(self._fetch, config, start, stop, counted),
                        self._store,
                        command.paths.input(shard),
                        file,
                        name=name,
                        retry_delays=self._retry_delays,
                    )
                    await self._guard.finish(state)
                    text = counted[0]
                    receipt = InputReceipt(
                        run=config.run,
                        config_sha256=config.sha256,
                        shard=shard,
                        id_start=start,
                        id_stop=stop,
                        input=_binding(part.stored),
                        rows=part.rows,
                        rows_by_text_source=text.counts(),
                        empty_titles=text.empty_titles,
                        releases=state.releases,
                        query_sha256=query_sha,
                        producer=self._producer,
                        completed_at=self._clock(),
                    )
                    await retried(
                        partial(documents.write, command.paths.input_receipt(shard), receipt),
                        self._retry_delays,
                    )
                    exported.append(shard)
                    rows += part.rows
        return ExportResult(
            selected=len(selected),
            exported=tuple(exported),
            skipped=len(selected) - len(todo),
            rows=rows,
        )

    async def _fetch(
        self, config: RunConfig, start: int, stop: int, counted: list[ShardText], file: Path
    ) -> None:
        """Export the range into ``file`` and keep its text counts for the receipt."""
        await self._source.export_inputs(start, stop, file)
        counted[:] = [await asyncio.to_thread(read_text, file, config, start, stop)]


class EmbedSubmission:
    def __init__(
        self,
        store: RunStore,
        jobs: EmbedJobs,
        limits: JobLimits,
        clock: Callable[[], datetime],
    ) -> None:
        self._store = store
        self._jobs = jobs
        self._limits = limits
        self._clock = clock

    async def embed(self, command: EmbedShards) -> EmbedResult:
        """Submit the selected shards that have inputs and lack vectors, within the caps."""
        documents = RunDocuments(self._store, command)
        config = command.config
        plan = await documents.plan()
        selected = select_shards(command.shards, plan.shards, plan.pilot)
        active = await self._jobs.active_embed_jobs(config.run)
        if active:
            raise RunRefused(f"{', '.join(active)} of this run is still active; wait for it")
        image = await self._image(documents, command)
        todo: list[int] = []
        without: list[int] = []
        done = 0
        for shard in selected:
            source = await documents.input(shard)
            if source is None:
                without.append(shard)
            elif await documents.vectors(shard, source, image) is not None:
                done += 1
            else:
                todo.append(shard)
        if without:
            listed = ", ".join(map(str, without[:20])) + (" …" if len(without) > 20 else "")
            raise RunRefused(
                f"{len(without)} selected shards have no valid inputs ({listed}); "
                "run okp embeddings export with the same --shards first"
            )
        worst = self._limits.worst_vm_hours(len(todo))
        if len(todo) > command.max_tasks:
            raise RunRefused(f"{len(todo)} shards to embed exceed --max-tasks {command.max_tasks}")
        if worst > command.max_vm_hours:
            raise RunRefused(
                f"{len(todo)} tasks could use {worst:.1f} VM-hours at worst, more than "
                f"--max-vm-hours {command.max_vm_hours:g}"
            )
        name = None
        if todo:
            pilot = set(plan.pilot)
            job = EmbedJob(
                run=config.run,
                bucket=command.bucket,
                shards=tuple(todo),
                image_digest=image,
                phase="pilot" if all(shard in pilot for shard in todo) else "rest",
            )
            name = await self._jobs.submit_embed(job)
        return EmbedResult(
            job=name,
            submitted=tuple(todo),
            done=done,
            without_inputs=tuple(without),
            worst_vm_hours=round(worst, 2),
        )

    async def _image(self, documents: RunDocuments, command: EmbedShards) -> ImageDigest:
        lock = await documents.lock()
        if lock is not None:
            if command.image_digest not in (None, lock.image_digest):
                raise RunRefused(
                    f"the run is locked to {lock.image_digest}; a new image needs a new run"
                )
            return lock.image_digest
        if command.image_digest is None:
            raise RunRefused("the run's first job needs --image-digest of the pipelines-gpu image")
        config = command.config
        lock = RunLock(
            run=config.run,
            config_sha256=config.sha256,
            image_digest=command.image_digest,
            locked_at=self._clock(),
        )
        data = lock.model_dump_json(indent=2).encode()
        if await self._store.create(command.paths.lock, data, content_type=JSON) is None:
            raise ArchiveConflict(f"{command.paths.lock} appeared meanwhile; rerun embed")
        return lock.image_digest


class ShardEmbedding:
    """One Batch task: embed one shard's text and write its vectors, then its receipt."""

    def __init__(
        self,
        *,
        store: RunStore,
        encoder: TextEncoder,
        producer: Producer,
        clock: Callable[[], datetime],
        attempt: int = 0,
    ) -> None:
        self._store = store
        self._encoder = encoder
        self._producer = producer
        self._clock = clock
        self._attempt = attempt

    async def embed_shard(self, command: EmbedShard) -> EmbedShardResult:
        began = time.monotonic()
        documents = RunDocuments(self._store, command)
        config = command.config
        paths = command.paths
        lock = await documents.lock()
        if lock is None:
            raise RunRefused(f"{paths.lock} is missing; tasks run only from okp embeddings embed")
        image = self._producer.image_digest
        if image != lock.image_digest:
            raise RunRefused(
                f"this task runs {image}, but the run is locked to {lock.image_digest}"
            )
        source = await documents.input(command.shard)
        if source is None:
            raise RunRefused(f"shard {command.shard} has no valid inputs")
        done = await documents.vectors(command.shard, source, lock.image_digest)
        if done is not None:
            return EmbedShardResult(
                shard=command.shard,
                vectors=paths.vectors(command.shard),
                rows=done.rows,
                skipped=True,
            )
        with TemporaryDirectory() as scratch:
            raw = Path(scratch) / "input.parquet"
            out = Path(scratch) / "vectors.parquet"
            await self._download(paths.input(command.shard), source, raw)
            text = await asyncio.to_thread(read_text, raw, config, source.id_start, source.id_stop)
            if text.counts() != source.rows_by_text_source or text.empty_titles != (
                source.empty_titles
            ):
                raise ShardInvalid(f"shard {command.shard} does not match its input receipt")
            read_seconds = time.monotonic() - began
            device, versions = await self._encoder.device()
            loaded = time.monotonic()
            tokens, vectors, by_source, count = await self._encode(config, text)
            encoded = time.monotonic()
            table = vector_table(config, text, tokens, vectors, input_sha=source.input.crc32c)
            await asyncio.to_thread(write_vectors, table, out)
            stored = await self._store.replace_file(
                paths.vectors(command.shard), out, content_type=PARQUET
            )
        metrics = ShardMetrics(
            attempt=self._attempt,
            device=device,
            versions=versions,
            read_seconds=read_seconds,
            load_seconds=loaded - began - read_seconds,
            encode_seconds=encoded - loaded,
            write_seconds=time.monotonic() - encoded,
            wall_seconds=time.monotonic() - began,
            batches=count,
            by_text_source=by_source,
            gpu=await self._encoder.gpu_stats(),
        )
        receipt = VectorReceipt(
            run=config.run,
            config_sha256=config.sha256,
            shard=command.shard,
            input=source.input,
            vectors=_binding(stored),
            image_digest=lock.image_digest,
            rows=table.num_rows,
            rows_by_text_source=text.counts(),
            metrics=metrics,
            producer=self._producer,
            completed_at=self._clock(),
        )
        await documents.write(paths.vector_receipt(command.shard), receipt)
        return EmbedShardResult(
            shard=command.shard,
            vectors=paths.vectors(command.shard),
            rows=table.num_rows,
            skipped=False,
        )

    async def _download(self, path: ObjectPath, source: InputReceipt, file: Path) -> None:
        stream = await self._store.open_read(
            ObjectRef(path=path, generation=source.input.generation)
        )
        size = 0
        with file.open("wb") as sink:
            async with aclosing(stream.chunks) as chunks:
                async for chunk in chunks:
                    size += len(chunk)
                    sink.write(chunk)
        if size != source.input.size:
            raise ShardInvalid(f"{path} has {size} bytes, its receipt {source.input.size}")

    async def _encode(
        self, config: RunConfig, text: ShardText
    ) -> tuple[list[int], np.ndarray, dict[TextSource, SourceMetrics], int]:
        """Each text source on its own, length-bucketed, so its speed is measured apart."""
        tokens = [0] * len(text.texts)
        vectors = np.zeros((len(text.texts), config.dim), dtype=np.float32)
        metrics: dict[TextSource, SourceMetrics] = {}
        count = 0
        for kind in TEXT_SOURCES:
            members = [index for index, source in enumerate(text.sources) if source == kind]
            started = time.monotonic()
            lengths = await self._encoder.count_tokens([text.texts[index] for index in members])
            used = padded = 0
            for group in batches(lengths, config.max_tokens, config.max_batch_tokens):
                rows = [members[index] for index in group]
                encoded = await self._encoder.encode([text.texts[row] for row in rows])
                if encoded.shape != (len(rows), config.dim):
                    raise EncoderUnavailable(f"the encoder returned shape {encoded.shape}")
                vectors[rows] = encoded
                capped = [min(lengths[index], config.max_tokens) for index in group]
                used += sum(capped)
                padded += max(capped) * len(capped)
                count += 1
            for index, length in zip(members, lengths, strict=True):
                tokens[index] = length
            metrics[kind] = SourceMetrics(
                papers=len(members),
                tokens=used,
                padded_tokens=padded,
                truncated=sum(length > config.max_tokens for length in lengths),
                encode_seconds=time.monotonic() - started,
            )
        return tokens, vectors, metrics, count


class RunReport:
    def __init__(self, store: RunStore, jobs: EmbedJobs, clock: Callable[[], datetime]) -> None:
        self._store = store
        self._jobs = jobs
        self._clock = clock

    async def report(self, command: ReportRun) -> ReportResult:
        """Sum the receipts of the selected shards and project the whole plan from them."""
        documents = RunDocuments(self._store, command)
        plan = await documents.plan()
        lock = await documents.lock()
        image = None if lock is None else lock.image_digest
        selected = select_shards(command.shards, plan.shards, plan.pilot)
        receipts: list[VectorReceipt] = []
        inputs: list[InputReceipt] = []
        for shard in selected:
            source = await documents.input(shard, present=False)
            if source is None:
                continue
            inputs.append(source)
            done = await documents.vectors(shard, source, image)
            if done is not None:
                receipts.append(done)
        jobs = [await self._jobs.describe(name) for name in command.jobs]
        summary = summarise(plan, selected, inputs, receipts)
        summary["jobs"] = [job.model_dump(mode="json") for job in jobs]
        summary["image_digest"] = image
        summary["written_at"] = self._clock().isoformat()
        json_path = command.paths.report(f"{command.name}.json")
        markdown_path = command.paths.report(f"{command.name}.md")
        await self._store.replace(
            json_path, json.dumps(summary, indent=2).encode(), content_type=JSON
        )
        await self._store.replace(
            markdown_path, markdown(command.name, summary).encode(), content_type=MARKDOWN
        )
        return ReportResult(
            json_path=json_path,
            markdown_path=markdown_path,
            shards_done=len(receipts),
            shards_selected=len(selected),
            papers=sum(receipt.rows for receipt in receipts),
            papers_per_second=cast(float | None, summary["papers_per_second"]),
        )


def summarise(
    plan: ShardPlan,
    selected: Sequence[int],
    inputs: Sequence[InputReceipt],
    receipts: Sequence[VectorReceipt],
) -> dict[str, object]:
    """Counts, speeds and projections of the done shards; every figure is from receipts."""
    papers = sum(receipt.rows for receipt in receipts)
    wall = sum(receipt.metrics.wall_seconds for receipt in receipts)
    sources: dict[str, dict[str, float | int | None]] = {}
    for kind in TEXT_SOURCES:
        parts = [receipt.metrics.by_text_source[kind] for receipt in receipts]
        count = sum(part.papers for part in parts)
        tokens = sum(part.tokens for part in parts)
        seconds = sum(part.encode_seconds for part in parts)
        padded = sum(part.padded_tokens for part in parts)
        sources[kind] = {
            "papers": count,
            "tokens": tokens,
            "truncated": sum(part.truncated for part in parts),
            "encode_seconds": round(seconds, 1),
            "papers_per_second": round(count / seconds, 1) if seconds else None,
            "tokens_per_second": round(tokens / seconds) if seconds else None,
            "padding_share": round(1 - tokens / padded, 3) if padded else None,
        }
    gpu = [receipt.metrics.gpu for receipt in receipts if receipt.metrics.gpu is not None]
    total_samples = sum(stats.samples for stats in gpu)
    seconds_per_paper = wall / papers if papers else None
    return {
        "run": plan.run,
        "config_sha256": plan.config_sha256,
        "shards_selected": len(selected),
        "shards_exported": len(inputs),
        "shards_done": len(receipts),
        "papers": papers,
        "papers_exported": sum(source.rows for source in inputs),
        "empty_titles": sum(source.empty_titles for source in inputs),
        "rows_by_text_source": {
            kind: sum(receipt.rows_by_text_source.get(kind, 0) for receipt in receipts)
            for kind in TEXT_SOURCES
        },
        "wall_seconds": round(wall, 1),
        "papers_per_second": round(papers / wall, 1) if wall else None,
        "by_text_source": sources,
        "attempts_after_preemption": sum(receipt.metrics.attempt for receipt in receipts),
        "gpu_utilisation_mean": (
            round(sum(stats.utilisation_mean * stats.samples for stats in gpu) / total_samples, 1)
            if total_samples
            else None
        ),
        "gpu_memory_max_mib": max((stats.memory_max_mib for stats in gpu), default=None),
        "gpu_power_mean_watts": (
            round(sum(stats.power_mean_watts * stats.samples for stats in gpu) / total_samples, 1)
            if total_samples
            else None
        ),
        "plan_papers": plan.total,
        "projected_task_hours_for_plan": (
            round(seconds_per_paper * plan.total / 3600, 1) if seconds_per_paper else None
        ),
        "note": (
            "Task hours count the time inside tasks only; VM boots and image pulls come on top. "
            "Billed cost: Cloud Billing reports filtered on the label okp-run."
        ),
    }


def markdown(name: str, summary: dict[str, object]) -> str:
    lines = [f"# Embedding run {summary['run']}: report {name}", ""]
    for key in (
        "shards_selected",
        "shards_exported",
        "shards_done",
        "papers",
        "empty_titles",
        "wall_seconds",
        "papers_per_second",
        "attempts_after_preemption",
        "gpu_utilisation_mean",
        "gpu_memory_max_mib",
        "gpu_power_mean_watts",
        "plan_papers",
        "projected_task_hours_for_plan",
    ):
        lines.append(f"- {key}: {summary[key]}")
    lines += [
        "",
        "| text source | papers | papers/s | tokens/s | padding |",
        "|---|---|---|---|---|",
    ]
    by_source = cast(dict[str, dict[str, object]], summary["by_text_source"])
    for kind, figures in by_source.items():
        lines.append(
            f"| {kind} | {figures['papers']} | {figures['papers_per_second']} | "
            f"{figures['tokens_per_second']} | {figures['padding_share']} |"
        )
    lines += ["", str(summary["note"]), ""]
    return "\n".join(lines)


class RunValidation:
    def __init__(self, store: RunStore, clock: Callable[[], datetime]) -> None:
        self._store = store
        self._clock = clock

    async def validate(self, command: ValidateRun) -> ValidateResult:
        """Check every selected shard's vectors against its receipts and the run's rules."""
        documents = RunDocuments(self._store, command)
        config = command.config
        plan = await documents.plan()
        lock = await documents.lock()
        image = None if lock is None else lock.image_digest
        selected = select_shards(command.shards, plan.shards, plan.pilot)
        checks: list[ShardCheck] = []
        failures: list[str] = []
        with TemporaryDirectory() as scratch:
            file = Path(scratch) / "vectors.parquet"
            for shard in selected:
                source = await documents.input(shard, present=False)
                done = None if source is None else await documents.vectors(shard, source, image)
                if source is None or done is None:
                    failures.append(f"shard {shard}: no valid inputs or vectors")
                    continue
                ref = ObjectRef(
                    path=command.paths.vectors(shard), generation=done.vectors.generation
                )
                await _save(self._store, ref, file)
                check = await asyncio.to_thread(check_shard, file, config, source, done)
                checks.append(check)
                failures += [f"shard {shard}: {problem}" for problem in check.problems]
        passed = not failures
        report = {
            "run": config.run,
            "config_sha256": config.sha256,
            "shards": list(selected),
            "passed": passed,
            "failures": failures,
            "checks": [check.as_json() for check in checks],
            "written_at": self._clock().isoformat(),
        }
        path = command.paths.report(f"validation-{command.name}.json")
        await self._store.replace(path, json.dumps(report, indent=2).encode(), content_type=JSON)
        return ValidateResult(
            report=path, shards=len(selected), passed=passed, failures=tuple(failures[:50])
        )


async def _save(store: RunStore, ref: ObjectRef, file: Path) -> None:
    stream = await store.open_read(ref)
    with file.open("wb") as sink:
        async with aclosing(stream.chunks) as chunks:
            async for chunk in chunks:
                sink.write(chunk)


class InputCleanup:
    def __init__(self, store: RunStore) -> None:
        self._store = store

    async def cleanup(self, command: CleanupInputs) -> CleanupResult:
        """Delete every shard's exported text, keeping the receipts, after a full validation."""
        documents = RunDocuments(self._store, command)
        plan = await documents.plan()
        path = command.paths.report(f"validation-{command.validation}.json")
        stored = await self._store.stat(path)
        data = None if stored is None else await read_small(self._store, stored, DOCUMENT_LIMIT)
        report = cast(dict[str, object], json.loads(data)) if data else {}
        shards = cast(list[int], report.get("shards", []))
        if (
            report.get("passed") is not True
            or report.get("config_sha256") != command.config.sha256
            or sorted(shards) != list(range(plan.shards))
        ):
            raise RunRefused(
                f"{path} is missing, failed or does not cover every shard; run "
                f"okp embeddings validate --shards all --name {command.validation} first"
            )
        lock = await documents.lock()
        image = None if lock is None else lock.image_digest
        checked = {
            cast(int, check["shard"]): cast(int, check["vectors_generation"])
            for check in cast(list[dict[str, object]], report.get("checks", []))
        }
        deleted = 0
        for shard in range(plan.shards):
            source = await documents.input(shard, present=False)
            done = None if source is None else await documents.vectors(shard, source, image)
            if source is None or done is None or checked.get(shard) != done.vectors.generation:
                raise RunRefused(f"shard {shard} changed since {path}; validate again")
        for shard in range(plan.shards):
            source = await documents.input(shard, present=False)
            if source is not None and await self._store.delete(
                command.paths.input(shard), source.input.generation
            ):
                deleted += 1
        return CleanupResult(deleted=deleted, kept_receipts=plan.shards)


__all__ = [
    "EmbedSubmission",
    "InputCleanup",
    "InputExport",
    "JobLimits",
    "RunDocuments",
    "RunPlanner",
    "RunReport",
    "RunValidation",
    "ShardEmbedding",
]
