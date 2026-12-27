"""Plan, export, embed, report, validate and clean up an embedding run.

Every step skips what a valid receipt already covers, so a pilot's shards are never redone
when the same commands run again with ``--shards all``, also after the inputs are cleaned up.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import time
from collections.abc import Awaitable, Callable, Iterable, Sequence
from contextlib import AbstractAsyncContextManager, aclosing
from dataclasses import dataclass
from datetime import datetime
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal, cast

import numpy as np
import numpy.typing as npt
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
    ValidationCheck,
    ValidationReport,
    VectorReceipt,
    compact,
    pilot_shards,
    select_shards,
)
from openknowledge_core.embedding_runs.ports import EmbedJobs, InputSource, RunStore, TextEncoder
from openknowledge_core.embedding_runs.shards import (
    ShardText,
    TextCounts,
    batches,
    count_text,
    read_text,
    vector_table,
    write_vectors,
)
from openknowledge_core.embedding_runs.validation import check_vectors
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
# Receipt reads in flight at once: about 3,000 shards take seconds, not minutes.
CONCURRENCY = 32
# A GPU task's GCS calls retry after these waits, so one 503 or reset does not lose a shard.
TASK_RETRY_DELAYS = (10.0, 30.0, 90.0)
# What the input query reads, as applied-release targets.
RELEASE_TARGETS = (
    "papers",
    "paper_xwalk",
    "paper_xwalk@openalex_works",
    "paper_abstract_best",
    "paper_abstract_best@openalex_works",
)

type OpenEncoder = Callable[[], AbstractAsyncContextManager[TextEncoder]]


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


async def bounded[T, R](
    items: Iterable[T], call: Callable[[T], Awaitable[R]], limit: int = CONCURRENCY
) -> list[R]:
    """``call`` on every item, at most ``limit`` at once, results in the items' order."""
    gate = asyncio.Semaphore(limit)

    async def one(item: T) -> R:
        async with gate:
            return await call(item)

    return list(await asyncio.gather(*(one(item) for item in items)))


def _binding(stored: StoredObject) -> ObjectBinding:
    return ObjectBinding(generation=stored.ref.generation, size=stored.size, crc32c=stored.crc32c)


async def download(store: RunStore, path: ObjectPath, binding: ObjectBinding, file: Path) -> None:
    """The object at its receipt's generation; a retry starts the file over.

    ``open_read`` checks the CRC32C, so a damaged transfer never becomes a file of the right size.
    """
    stream = await store.open_read(ObjectRef(path=path, generation=binding.generation))
    size = 0
    with file.open("wb") as sink:
        async with aclosing(stream.chunks) as chunks:
            async for chunk in chunks:
                size += len(chunk)
                sink.write(chunk)
    if size != binding.size:
        raise ShardInvalid(f"{path} has {size} bytes, its receipt {binding.size}")


def _same(stored: StoredObject | None, binding: ObjectBinding) -> bool:
    return stored is not None and _binding(stored) == binding


type Status = Literal["done", "empty", "ready", "missing"]


@dataclass(frozen=True)
class ShardState:
    """Where one shard stands, from its receipts and the objects they name.

    ``done``: vectors of its current input exist. ``empty``: its input has no text to embed.
    Both stay so once the inputs are cleaned up. ``ready``: its input is there, vectors not.
    ``missing``: it needs an export first.
    """

    shard: int
    input: InputReceipt | None
    vectors: VectorReceipt | None
    present: bool
    """Whether the input object its receipt names is still there."""

    @property
    def status(self) -> Status:
        if self.input is not None and self.vectors is not None:
            return "done"
        if self.input is not None and not any(self.input.rows_by_text_source.values()):
            return "empty"
        if self.input is not None and self.present:
            return "ready"
        return "missing"


class RunDocuments:
    """Reads a run's plan and receipts and holds them to its config."""

    def __init__(self, store: RunStore, command: RunCommand, delays: Sequence[float] = ()) -> None:
        self.store = store
        self.config = command.config
        self.paths = command.paths
        self.delays = delays

    def own[D: InputReceipt | VectorReceipt | ShardPlan | RunLock](self, document: D) -> D:
        if document.run != self.config.run or document.config_sha256 != self.config.sha256:
            raise RunRefused(
                f"a document of run {document.run} has config {document.config_sha256[:12]}, "
                f"not this code's {self.config.sha256[:12]}; a changed config needs a new run"
            )
        return document

    async def _read[D: InputReceipt | VectorReceipt | ShardPlan | RunLock](
        self, path: ObjectPath, kind: type[D]
    ) -> D | None:
        found = await retried(partial(read_document, self.store, path, kind), self.delays)
        return None if found is None else self.own(found[0])

    async def _stat(self, path: ObjectPath) -> StoredObject | None:
        return await retried(partial(self.store.stat, path), self.delays)

    async def plan(self) -> ShardPlan:
        plan = await self._read(self.paths.plan, ShardPlan)
        if plan is None:
            raise RunRefused(f"{self.paths.plan} is missing; run okp embeddings plan first")
        return plan

    async def lock(self) -> RunLock | None:
        return await self._read(self.paths.lock, RunLock)

    async def state(self, shard: int, image: ImageDigest | None) -> ShardState:
        source = await self._read(self.paths.input_receipt(shard), InputReceipt)
        if source is None:
            return ShardState(shard, None, None, present=False)
        present = _same(await self._stat(self.paths.input(shard)), source.input)
        vectors = await self._read(self.paths.vector_receipt(shard), VectorReceipt)
        if vectors is not None:
            if image is not None and vectors.image_digest != image:
                raise RunRefused(
                    f"shard {shard} was embedded with {vectors.image_digest}, not the run's {image}"
                )
            current = await self._stat(self.paths.vectors(shard))
            if vectors.input != source.input or not _same(current, vectors.vectors):
                vectors = None
        return ShardState(shard, source, vectors, present)

    async def states(self, shards: Sequence[int], image: ImageDigest | None) -> list[ShardState]:
        return await bounded(shards, partial(self.state, image=image))

    async def write(self, path: ObjectPath, document: BaseModel) -> None:
        data = document.model_dump_json(indent=2).encode()
        await retried(partial(self.store.replace, path, data, content_type=JSON), self.delays)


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
    """Export the text of each selected shard that has neither inputs nor finished vectors."""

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

        A shard whose tables changed while it was read gets no receipt; a rerun exports it
        again. A done or empty shard is never exported again, also once its inputs are gone,
        so its vectors stay current.
        """
        documents = RunDocuments(self._store, command)
        config = command.config
        plan = await documents.plan()
        lock = await documents.lock()
        selected = select_shards(command.shards, plan.shards, plan.pilot)
        states = await documents.states(selected, None if lock is None else lock.image_digest)
        todo = [state.shard for state in states if state.status == "missing"]
        query_sha = hashlib.sha256((await self._source.input_query()).encode()).hexdigest()
        exported: list[int] = []
        rows = 0
        if todo:
            guard = await self._guard.start()
            with TemporaryDirectory() as scratch:
                file = Path(scratch) / "shard.parquet"
                for shard in todo:
                    start = shard * config.shard_width
                    stop = start + config.shard_width
                    counted: list[TextCounts] = []
                    part = await export_part(
                        partial(self._fetch, config, start, stop, counted),
                        self._store,
                        command.paths.input(shard),
                        file,
                        name=f"shard {shard}",
                        retry_delays=self._retry_delays,
                    )
                    await self._guard.finish(guard)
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
                        releases=guard.releases,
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
        self, config: RunConfig, start: int, stop: int, counted: list[TextCounts], file: Path
    ) -> None:
        """Export the range into ``file`` and keep its text counts for the receipt."""
        await self._source.export_inputs(start, stop, file)
        counted[:] = [await asyncio.to_thread(count_text, file, config, start, stop)]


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
        """Submit the selected shards that have inputs and lack vectors, within the caps.

        The run's image is locked in ``run.json`` only once every check has passed, right
        before the first job, so a refused or empty submission locks nothing.
        """
        documents = RunDocuments(self._store, command)
        config = command.config
        plan = await documents.plan()
        selected = select_shards(command.shards, plan.shards, plan.pilot)
        active = await self._jobs.active_embed_jobs(config.run)
        if active:
            raise RunRefused(f"{', '.join(active)} of this run is still active; wait for it")
        lock = await documents.lock()
        image = self._image(lock, command)
        states = await documents.states(selected, image)
        todo = [state.shard for state in states if state.status == "ready"]
        without = [state.shard for state in states if state.status == "missing"]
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
            if lock is None:
                await self._lock(command, image)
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
            done=sum(state.status == "done" for state in states),
            empty=sum(state.status == "empty" for state in states),
            without_inputs=(),
            worst_vm_hours=round(worst, 2),
        )

    @staticmethod
    def _image(lock: RunLock | None, command: EmbedShards) -> ImageDigest:
        if lock is not None:
            if command.image_digest not in (None, lock.image_digest):
                raise RunRefused(
                    f"the run is locked to {lock.image_digest}; a new image needs a new run"
                )
            return lock.image_digest
        if command.image_digest is None:
            raise RunRefused("the run's first job needs --image-digest of the pipelines-gpu image")
        return command.image_digest

    async def _lock(self, command: EmbedShards, image: ImageDigest) -> None:
        config = command.config
        lock = RunLock(
            run=config.run, config_sha256=config.sha256, image_digest=image, locked_at=self._clock()
        )
        data = lock.model_dump_json(indent=2).encode()
        if await self._store.create(command.paths.lock, data, content_type=JSON) is None:
            raise ArchiveConflict(f"{command.paths.lock} appeared meanwhile; rerun embed")


class ShardEmbedding:
    """One Batch task: embed one shard's text, check it, then write its vectors and receipt.

    The model is loaded only for a shard that needs it, and its load time counts in the
    shard's timings. GCS calls retry after transient failures.
    """

    def __init__(
        self,
        *,
        store: RunStore,
        encoder: OpenEncoder,
        producer: Producer,
        clock: Callable[[], datetime],
        attempt: int = 0,
        retry_delays: Sequence[float] = TASK_RETRY_DELAYS,
    ) -> None:
        self._store = store
        self._encoder = encoder
        self._producer = producer
        self._clock = clock
        self._attempt = attempt
        self._delays = retry_delays

    async def embed_shard(self, command: EmbedShard) -> EmbedShardResult:
        began = time.monotonic()
        documents = RunDocuments(self._store, command, self._delays)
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
        state = await documents.state(command.shard, lock.image_digest)
        if state.status in ("done", "empty"):
            rows = 0 if state.vectors is None else state.vectors.rows
            return EmbedShardResult(
                shard=command.shard, vectors=paths.vectors(command.shard), rows=rows, skipped=True
            )
        source = state.input
        if state.status != "ready" or source is None:
            raise RunRefused(f"shard {command.shard} has no valid inputs")
        with TemporaryDirectory() as scratch:
            raw = Path(scratch) / "input.parquet"
            out = Path(scratch) / "vectors.parquet"
            await retried(
                partial(download, self._store, paths.input(command.shard), source.input, raw),
                self._delays,
            )
            text = await asyncio.to_thread(read_text, raw, config, source.id_start, source.id_stop)
            if text.counts() != source.rows_by_text_source or (
                text.empty_titles != source.empty_titles
            ):
                raise ShardInvalid(f"shard {command.shard} does not match its input receipt")
            read_seconds = time.monotonic() - began
            async with self._encoder() as encoder:
                loaded = time.monotonic()
                device, versions = await encoder.device()
                tokens, vectors, by_source, count = await _encode(encoder, config, text)
                encoded = time.monotonic()
                gpu = await encoder.gpu_stats()
            table = vector_table(config, text, tokens, vectors, input_sha=source.input.crc32c)
            await asyncio.to_thread(write_vectors, table, out)
            check, problems = await asyncio.to_thread(
                check_vectors, out, config, source.id_start, source.id_stop, text.counts()
            )
            if problems:
                raise ShardInvalid(f"shard {command.shard}: {'; '.join(problems[:5])}")
            upload = partial(
                self._store.replace_file, paths.vectors(command.shard), out, content_type=PARQUET
            )
            stored = await retried(upload, self._delays)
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
            gpu=gpu,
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
            check=check,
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


async def _encode(
    encoder: TextEncoder, config: RunConfig, text: ShardText
) -> tuple[list[int], npt.NDArray[np.float32], dict[TextSource, SourceMetrics], int]:
    """Each text source on its own, length-bucketed, so its speed is measured apart."""
    tokens = [0] * len(text.texts)
    vectors = np.zeros((len(text.texts), config.dim), dtype=np.float32)
    metrics: dict[TextSource, SourceMetrics] = {}
    count = 0
    for kind in TEXT_SOURCES:
        members = [index for index, source in enumerate(text.sources) if source == kind]
        started = time.monotonic()
        lengths = await encoder.count_tokens([text.texts[index] for index in members])
        used = padded = 0
        for group in batches(lengths, config.max_tokens, config.max_batch_tokens):
            rows = [members[index] for index in group]
            encoded = await encoder.encode([text.texts[row] for row in rows])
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
        states = await documents.states(selected, image)
        jobs = [await self._jobs.describe(name) for name in command.jobs]
        summary = summarise(plan, selected, states)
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
            shards_done=sum(state.status == "done" for state in states),
            shards_selected=len(selected),
            papers=cast(int, summary["papers"]),
            papers_per_second=cast(float | None, summary["papers_per_second"]),
        )


def summarise(
    plan: ShardPlan, selected: Sequence[int], states: Sequence[ShardState]
) -> dict[str, object]:
    """Counts, speeds and projections of the done shards; every figure is from receipts."""
    inputs = [state.input for state in states if state.input is not None]
    receipts = [state.vectors for state in states if state.vectors is not None]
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
        "shards_empty": sum(state.status == "empty" for state in states),
        "papers": papers,
        "papers_exported": sum(source.rows for source in inputs),
        "empty_titles": sum(source.empty_titles for source in inputs),
        "rows_by_text_source": {
            kind: sum(receipt.rows_by_text_source.get(kind, 0) for receipt in receipts)
            for kind in TEXT_SOURCES
        },
        "wall_seconds": round(wall, 1),
        "load_seconds": round(sum(receipt.metrics.load_seconds for receipt in receipts), 1),
        "papers_per_second": round(papers / wall, 1) if wall else None,
        "by_text_source": sources,
        "attempts_after_preemption": sum(receipt.metrics.attempt for receipt in receipts),
        "int8_cosine_min": min(
            (r.check.int8_cosine_min for r in receipts if r.check.int8_cosine_min is not None),
            default=None,
        ),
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
            "Task hours count the time inside tasks, model load included; VM boots and image "
            "pulls come on top. Billed cost: Cloud Billing reports filtered on the label okp-run."
        ),
    }


def markdown(name: str, summary: dict[str, object]) -> str:
    lines = [f"# Embedding run {summary['run']}: report {name}", ""]
    for key in (
        "image_digest",
        "shards_selected",
        "shards_exported",
        "shards_done",
        "shards_empty",
        "papers",
        "empty_titles",
        "wall_seconds",
        "load_seconds",
        "papers_per_second",
        "attempts_after_preemption",
        "int8_cosine_min",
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
    jobs = cast(list[dict[str, object]], summary.get("jobs", []))
    if jobs:
        lines += ["", "| job | state | tasks | run seconds |", "|---|---|---|---|"]
        for job in jobs:
            lines.append(
                f"| {job['name']} | {job['state']} | {job['tasks']} | {job['run_seconds']} |"
            )
    lines += ["", str(summary["note"]), ""]
    return "\n".join(lines)


class RunValidation:
    def __init__(self, store: RunStore, clock: Callable[[], datetime]) -> None:
        self._store = store
        self._clock = clock

    async def validate(self, command: ValidateRun) -> ValidateResult:
        """Check the selected shards from their receipts alone, without downloading vectors.

        Each task checked its own vectors before writing its receipt (order, provenance,
        finite non-zero vectors, int8 fidelity); here every shard must be done or empty, its
        counts must agree across both receipts, and its vector object must be the one its
        receipt names.
        """
        documents = RunDocuments(self._store, command)
        config = command.config
        plan = await documents.plan()
        lock = await documents.lock()
        selected = select_shards(command.shards, plan.shards, plan.pilot)
        states = await documents.states(selected, None if lock is None else lock.image_digest)
        failures: list[str] = []
        checks: list[ValidationCheck] = []
        for state in states:
            problem = _receipt_problem(state)
            if problem is not None:
                failures.append(problem)
                continue
            source = state.input
            assert source is not None
            if state.status == "empty":
                checks.append(
                    ValidationCheck(
                        shard=state.shard,
                        status="empty",
                        input_generation=source.input.generation,
                    )
                )
                continue
            done = state.vectors
            assert done is not None
            checks.append(
                ValidationCheck(
                    shard=state.shard,
                    status="done",
                    input_generation=source.input.generation,
                    vectors_generation=done.vectors.generation,
                    rows=done.rows,
                    int8_cosine_min=done.check.int8_cosine_min,
                    norms=done.check.norms,
                )
            )
        passed = not failures
        report = ValidationReport(
            run=config.run,
            config_sha256=config.sha256,
            shards=tuple(selected),
            passed=passed,
            failures=tuple(failures),
            checks=tuple(checks),
            written_at=self._clock(),
        )
        path = command.paths.report(f"validation-{command.name}.json")
        data = report.model_dump_json(indent=2, exclude_unset=True).encode()
        await self._store.replace(path, data, content_type=JSON)
        return ValidateResult(
            report=path, shards=len(selected), passed=passed, failures=tuple(failures[:50])
        )


def _receipt_problem(state: ShardState) -> str | None:
    source = state.input
    if source is None:
        return f"shard {state.shard}: {state.status}, no current vectors"
    if source.rows != source.empty_titles + sum(source.rows_by_text_source.values()):
        return f"shard {state.shard}: input receipt rows disagree with its counts"
    if state.status == "empty":
        return None
    done = state.vectors
    if state.status != "done" or done is None:
        return f"shard {state.shard}: {state.status}, no current vectors"
    if done.rows_by_text_source != source.rows_by_text_source:
        return f"shard {state.shard}: rows by text source disagree"
    if done.rows != sum(source.rows_by_text_source.values()):
        return f"shard {state.shard}: {done.rows} rows, inputs say otherwise"
    return None


async def require_validated(
    store: RunStore,
    command: RunCommand,
    name: str,
    shards: int,
    states: Sequence[ShardState],
    *,
    require_inputs: bool = False,
) -> None:
    """Refuse unless validation ``name`` passed for all ``shards`` and ``states`` are as it saw."""
    path = command.paths.report(f"validation-{name}.json")
    try:
        found = await read_document(store, path, ValidationReport)
    except ShardInvalid:  # damaged or edited, which another validation repairs
        found = None
    if found is None or not found[0].covers(command.config, shards):
        raise RunRefused(
            f"{path} is missing, failed or damaged, or does not cover every shard; run "
            f"okp embeddings validate --shards all --name {name} first"
        )
    by_shard = {check.shard: check for check in found[0].checks}
    if require_inputs and any(by_shard[state.shard].input_generation is None for state in states):
        raise RunRefused(
            f"{path} does not record input generations; run "
            f"okp embeddings validate --shards all --name {name} again before cleanup"
        )
    changed = tuple(
        state.shard for state in states if not _matches_check(state, by_shard[state.shard])
    )
    if changed:
        raise RunRefused(f"shards {compact(changed)} changed since {path}; validate again")


def _matches_check(state: ShardState, check: ValidationCheck) -> bool:
    if _receipt_problem(state) is not None:
        return False
    expected = (check.status, check.vectors_generation, check.rows)
    if _seen(state) != expected:
        return False
    if check.input_generation is not None:
        if state.input is None or state.input.input.generation != check.input_generation:
            return False
    return True


def _seen(state: ShardState) -> tuple[Status, int | None, int | None]:
    """What a validation records of the shard, down to the rows its receipt claims."""
    if state.vectors is None:
        return state.status, None, None
    return state.status, state.vectors.vectors.generation, state.vectors.rows


class InputCleanup:
    def __init__(self, store: RunStore) -> None:
        self._store = store

    async def cleanup(self, command: CleanupInputs) -> CleanupResult:
        """Delete every shard's exported text, keeping the receipts, after a full validation."""
        documents = RunDocuments(self._store, command)
        plan = await documents.plan()
        lock = await documents.lock()
        image = None if lock is None else lock.image_digest
        states = await documents.states(range(plan.shards), image)
        await require_validated(
            self._store, command, command.validation, plan.shards, states, require_inputs=True
        )

        async def delete(state: ShardState) -> bool:
            source = state.input
            if source is None or not state.present:
                return False
            return await self._store.delete(
                command.paths.input(state.shard), source.input.generation
            )

        deleted = sum(await bounded(states, delete))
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
    "ShardState",
    "bounded",
    "download",
    "require_validated",
]
