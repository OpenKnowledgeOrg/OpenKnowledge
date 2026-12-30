"""Tag runs: archetype tags for every paper from an embedding run's exported text.

A tag run reads ``embeddings/<input run>/plan.json`` and ``inputs/``, and writes only under
``embeddings/<tag run>/``: ``run.json`` (the lock), ``model/<classifier>/`` (the classifier
bundles, uploaded by hand), ``tags/`` (one ``ok-arch-v2`` shard and its receipt per input
shard) and ``reports/``. Papers with an abstract and title-only papers get their tags from
different classifiers, and every row names the one it came from.

Every step skips what a valid receipt already covers, as embedding does, so the same batch
ledger works. Nothing finished is ever written again: a shard's tags object and its receipt
are each created once, and a shard whose receipt no longer matches its input or tags is
refused, not redone; a changed model, calibration or rule needs a new tag run.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import resource
import time
from collections.abc import AsyncGenerator, Callable, Mapping, Sequence
from contextlib import AbstractAsyncContextManager, aclosing
from dataclasses import dataclass
from datetime import datetime
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal, cast

import numpy as np
import numpy.typing as npt
import pyarrow as pa
import pyarrow.parquet as pq
from pydantic import ValidationError

from openknowledge_contracts.manifests import ImageDigest, ObjectPath, ObjectRef, Producer
from openknowledge_core.embedding_runs.commands import (
    ReportResult,
    ReportTags,
    TagCommand,
    TagResult,
    TagShard,
    TagShardResult,
    TagShards,
    ValidateResult,
    ValidateTags,
)
from openknowledge_core.embedding_runs.errors import EncoderUnavailable, RunRefused, ShardInvalid
from openknowledge_core.embedding_runs.models import (
    TEXT_SOURCES,
    Calibration,
    ClassifierSpec,
    GpuStats,
    InputKind,
    InputReceipt,
    ObjectBinding,
    RunPaths,
    ShardPlan,
    SourceMetrics,
    TagCheck,
    TagClaim,
    TagJob,
    TagMetrics,
    TagReader,
    TagReceipt,
    TagRunConfig,
    TagRunLock,
    TagValidationCheck,
    TagValidationReport,
    TextSource,
    select_shards,
)
from openknowledge_core.embedding_runs.ports import ArchetypeClassifier, RunStore, TagJobs
from openknowledge_core.embedding_runs.service import (
    DOCUMENT_LIMIT,
    JSON,
    MARKDOWN,
    PARQUET,
    TASK_RETRY_DELAYS,
    JobLimits,
    RunDocuments,
    bounded,
    read_document,
)
from openknowledge_core.embedding_runs.shards import batches
from openknowledge_core.embedding_runs.tags import (
    MAX_SUM_ERROR,
    ShardPairs,
    calibration,
    check_decisions,
    check_origin,
    check_tags,
    decide,
    probabilities,
    read_pairs,
    tag_table,
    write_tags,
)
from openknowledge_core.ingestion.errors import (
    ArchiveConflict,
    BatchRequestRejected,
    IngestionError,
)
from openknowledge_core.ingestion.exports import retried
from openknowledge_core.ingestion.models import CheckedStream, StoredObject
from openknowledge_core.ingestion.service import read_small

type OpenClassifier = Callable[[Path, int], AbstractAsyncContextManager[ArchetypeClassifier]]
"""A classifier from a downloaded, checked bundle directory and its token limit."""
type TagStatus = Literal["done", "empty", "ready", "missing", "stale"]
UPLOAD_CHUNK = 8 << 20
READER_SLOTS = 32
"""Tag runs that can read one embedding run's text."""
log = logging.getLogger(__name__)


def _binding(stored: StoredObject) -> ObjectBinding:
    return ObjectBinding(generation=stored.ref.generation, size=stored.size, crc32c=stored.crc32c)


def lock_key(spec: ClassifierSpec, file: str) -> str:
    return f"{spec.classifier_id}/{file}"


@dataclass(frozen=True)
class TagState:
    """Where one shard stands for a tag run, from both runs' receipts.

    ``done``: tags of its current input exist. ``empty``: its input has no text. ``ready``: its
    input is there, tags not. ``missing``: no input receipt, or the input was cleaned up.
    ``stale``: a receipt exists but no longer matches its input or tags object; the run never
    overwrites it, so the shard needs a new tag run.
    """

    shard: int
    input: InputReceipt | None
    tags: TagReceipt | None
    present: bool
    stale: bool = False

    @property
    def status(self) -> TagStatus:
        if self.stale:
            return "stale"
        if self.input is not None and self.tags is not None:
            return "done"
        if self.input is not None and not any(self.input.rows_by_text_source.values()):
            return "empty"
        if self.input is not None and self.present:
            return "ready"
        return "missing"


class TagDocuments:
    """Reads the input run's plan and receipts and the tag run's own, each held to its config."""

    def __init__(self, store: RunStore, command: TagCommand, delays: Sequence[float] = ()) -> None:
        self.store = store
        self.config: TagRunConfig = command.config
        self.paths = command.paths
        self.delays = delays
        self.inputs = RunDocuments(store, command.inputs, delays)
        if self.inputs.config.sha256 != self.config.input_config_sha256:
            raise RunRefused(
                f"run {self.config.input_run} has config {self.inputs.config.sha256[:12]} in this "
                f"code, but tag run {self.config.run} reads {self.config.input_config_sha256[:12]}"
            )

    def own[D: TagReceipt | TagRunLock](self, document: D) -> D:
        if document.run != self.config.run or document.config_sha256 != self.config.sha256:
            raise RunRefused(
                f"a document of tag run {document.run} has config {document.config_sha256[:12]}, "
                f"not this code's {self.config.sha256[:12]}; a changed config needs a new run"
            )
        return document

    async def _read[D: TagReceipt | TagRunLock](self, path: ObjectPath, kind: type[D]) -> D | None:
        found = await retried(partial(read_document, self.store, path, kind), self.delays)
        return None if found is None else self.own(found[0])

    async def _stat(self, path: ObjectPath) -> StoredObject | None:
        return await retried(partial(self.store.stat, path), self.delays)

    async def plan(self) -> ShardPlan:
        return await self.inputs.plan()

    async def lock(self) -> TagRunLock | None:
        return await self._read(self.paths.lock, TagRunLock)

    async def state(self, shard: int, lock: TagRunLock | None) -> TagState:
        source, present = await self.inputs.input(shard)
        if source is None:
            return TagState(shard, None, None, present=False)
        foreign = sorted(set(source.releases.values()) - set(self.config.input_releases))
        if foreign:
            raise RunRefused(
                f"shard {shard}'s text was read at releases {foreign}, outside the frozen corpus "
                f"{self.config.corpus_release} ({', '.join(self.config.input_releases)})"
            )
        tags = await self._read(self.paths.tag_receipt(shard), TagReceipt)
        if tags is None:
            return TagState(shard, source, None, present)
        if lock is None:
            raise RunRefused(
                f"shard {shard} has tags, but {self.paths.lock} is missing, so nothing says which "
                "image and model objects the run is locked to; restore that object or start a new "
                "tag run"
            )
        if (
            tags.image_digest != lock.image_digest
            or tags.model_generations != lock.model_generations
        ):
            raise RunRefused(
                f"shard {shard} was tagged with {tags.image_digest} and other model objects "
                "than the run's lock"
            )
        current = await self._stat(self.paths.tags(shard))
        valid = (
            tags.input == source.input and current is not None and _binding(current) == tags.tags
        )
        return TagState(shard, source, tags if valid else None, present, stale=not valid)

    async def states(self, shards: Sequence[int], lock: TagRunLock | None) -> list[TagState]:
        return await bounded(shards, partial(self.state, lock=lock))

    async def write(self, path: ObjectPath, data: bytes, content_type: str = JSON) -> None:
        await retried(
            partial(self.store.replace, path, data, content_type=content_type), self.delays
        )


async def tag_readers(store: RunStore, inputs: RunPaths) -> list[tuple[TagReader, StoredObject]]:
    """The tag runs registered as reading the embedding run's text, and each one's object.

    The accounts may read under ``embeddings/`` by name but not list it, so every slot is read.
    """

    async def read(slot: int) -> tuple[TagReader, StoredObject] | None:
        return await read_document(store, inputs.reader(slot), TagReader)

    return [found for found in await bounded(range(READER_SLOTS), read) if found is not None]


async def register_reader(store: RunStore, command: TagCommand, now: datetime) -> None:
    """Name the tag run under its input run, once, so that no image's cleanup overlooks it."""
    config, inputs = command.config, command.inputs.paths
    if any(reader.run == config.run for reader, _ in await tag_readers(store, inputs)):
        return
    data = (
        TagReader(
            run=config.run,
            config_sha256=config.sha256,
            input_run=config.input_run,
            registered_at=now,
        )
        .model_dump_json(indent=2)
        .encode()
    )
    for slot in range(READER_SLOTS):  # created only if free, so no other run's entry is lost
        if await store.create(inputs.reader(slot), data, content_type=JSON) is not None:
            return
    raise RunRefused(f"all {READER_SLOTS} slots at {inputs.reader(0)} and after it are taken")


def _selected(selector: str, plan: ShardPlan) -> tuple[int, ...]:
    """The shards ``--shards`` names in the input run's plan, refused like any other input."""
    try:
        return select_shards(selector, plan.shards, plan.pilot)
    except ValueError as exc:
        raise RunRefused(str(exc)) from None


def _listed(shards: Sequence[int]) -> str:
    return ", ".join(map(str, shards[:20])) + (" …" if len(shards) > 20 else "")


@dataclass
class _Claim:
    """This command's ``submission.json``; kept if a job may exist that Batch did not confirm."""

    path: ObjectPath
    generation: int
    keep: bool = False


class TagSubmission:
    def __init__(
        self, store: RunStore, jobs: TagJobs, limits: JobLimits, clock: Callable[[], datetime]
    ) -> None:
        self._store = store
        self._jobs = jobs
        self._limits = limits
        self._clock = clock

    async def tag(self, command: TagShards) -> TagResult:
        """Submit the selected shards that have inputs and lack tags, within the caps.

        The first job locks the image and every bundle file's generation in ``run.json``, once
        each file is there with its pinned size and sha256; tasks then read exactly those objects.

        One command at a time: it holds ``submission.json``, created only if there is none, from
        before it looks for active jobs until its own job is submitted. Two commands could
        otherwise both find no active job and submit the same shards.
        """
        claim = await self._claim(command)
        try:
            return await self._submit(command, claim)
        finally:
            if not claim.keep:
                await self._release(claim)

    async def _claim(self, command: TagShards) -> _Claim:
        path = command.paths.claim
        claim = TagClaim(
            run=command.config.run,
            config_sha256=command.config.sha256,
            shards=command.shards,
            claimed_at=self._clock(),
        )
        data = claim.model_dump_json(indent=2).encode()
        stored = await self._store.create(path, data, content_type=JSON)
        if stored is not None:
            return _Claim(path, stored.ref.generation)
        held = await self._store.stat(path)
        if held is None:
            raise RunRefused("another tag command of this run just ended; run tag again")
        data = await read_small(self._store, held, DOCUMENT_LIMIT)
        try:
            other = TagClaim.model_validate_json(data or b"")
            whose = (
                f"another tag command of this run (--shards {other.shards}) has been submitting "
                f"since {other.claimed_at.isoformat()}"
            )
        except ValidationError:
            whose = f"another tag command of this run may be submitting, but {path} is damaged"
        raise RunRefused(
            f"{whose}; wait for it. If it stopped without finishing, make sure Batch lists no job "
            f"of {claim.run} that it may have created, then delete its claim: "
            f"gcloud storage rm {path}#{held.ref.generation}"
        )

    async def _release(self, claim: _Claim) -> None:
        try:
            await self._store.delete(claim.path, claim.generation)
        except IngestionError as exc:
            # The next tag refuses and says how to clear it; this one's outcome stands.
            log.warning("could not delete %s: %s", claim.path, exc)

    async def _submit(self, command: TagShards, claim: _Claim) -> TagResult:
        documents = TagDocuments(self._store, command)
        config = command.config
        plan = await documents.plan()
        selected = _selected(command.shards, plan)
        active = await self._jobs.active_tag_jobs(config.run)
        if active:
            raise RunRefused(f"{', '.join(active)} of this tag run is still active; wait for it")
        lock = await documents.lock()
        image = self._image(lock, command)
        # Before the inputs are looked up: a cleanup from now on sees that this run reads them.
        await register_reader(self._store, command, self._clock())
        states = await documents.states(selected, lock)
        stale = [state.shard for state in states if state.status == "stale"]
        if stale:
            raise RunRefused(
                f"{len(stale)} selected shards have tags that no longer match ({_listed(stale)}); "
                "a tag run never overwrites them: start a new tag run"
            )
        without = [state.shard for state in states if state.status == "missing"]
        if without:
            raise RunRefused(
                f"{len(without)} selected shards have no exported text of {config.input_run} "
                f"({_listed(without)}); export them there first, and run its cleanup-inputs "
                "only after this tag run is validated"
            )
        todo = [state.shard for state in states if state.status == "ready"]
        worst = self._limits.worst_vm_hours(len(todo))
        if len(todo) > command.max_tasks:
            raise RunRefused(f"{len(todo)} shards to tag exceed --max-tasks {command.max_tasks}")
        if worst > command.max_vm_hours:
            raise RunRefused(
                f"{len(todo)} tasks could use {worst:.1f} VM-hours at worst, more than "
                f"--max-vm-hours {command.max_vm_hours:g}"
            )
        name = None
        if todo:
            if lock is None:
                await self._lock(command, image)
            else:
                await self._still_locked(command, lock)
            pilot = set(plan.pilot)
            job = TagJob(
                run=config.run,
                bucket=command.bucket,
                shards=tuple(todo),
                image_digest=image,
                phase="pilot" if all(shard in pilot for shard in todo) else "rest",
            )
            claim.keep = True  # until Batch's answer says whether the job exists
            try:
                name = await self._jobs.submit_tag(job)
            except BatchRequestRejected:  # a client error: only then is there surely no job
                claim.keep = False
                raise
            claim.keep = False
        return TagResult(
            job=name,
            submitted=tuple(todo),
            done=sum(state.status == "done" for state in states),
            empty=sum(state.status == "empty" for state in states),
            worst_vm_hours=round(worst, 2),
        )

    async def _still_locked(self, command: TagShards, lock: TagRunLock) -> None:
        """Refuse if a task could not read a bundle file at the generation the run locked."""
        gone: list[str] = []
        for spec in command.config.classifiers:
            for item in spec.files:
                path = command.paths.model(spec.classifier_id, item.name)
                locked = lock.model_generations.get(lock_key(spec, item.name))
                stored = await self._store.stat(path)
                if stored is None or stored.ref.generation != locked:
                    now = "missing" if stored is None else f"now generation {stored.ref.generation}"
                    gone.append(f"{path}#{locked} is {now}")
        if gone:
            raise RunRefused(
                f"the tag run is locked to bundle files that are gone: {'; '.join(gone)}. "
                "Every task would fail on its GPU VM; an upload gets a new generation, so this "
                "needs a new tag run"
            )

    @staticmethod
    def _image(lock: TagRunLock | None, command: TagShards) -> ImageDigest:
        if lock is not None:
            if command.image_digest not in (None, lock.image_digest):
                raise RunRefused(
                    f"the tag run is locked to {lock.image_digest}; a new image needs a new run"
                )
            return lock.image_digest
        if command.image_digest is None:
            raise RunRefused("the tag run's first job needs --image-digest of pipelines-gpu")
        return command.image_digest

    async def _lock(self, command: TagShards, image: ImageDigest) -> None:
        config = command.config
        generations: dict[str, int] = {}
        for spec in config.classifiers:
            for item in spec.files:
                path = command.paths.model(spec.classifier_id, item.name)
                stored = await self._store.stat(path)
                if stored is None or stored.size != item.size:
                    raise RunRefused(
                        f"{path} is missing or not {item.size} bytes; upload the bundles first"
                    )
                # Both weights files have the same size, so only the content tells them apart.
                digest = await _stored_sha256(self._store, stored)
                if digest != item.sha256:
                    raise RunRefused(
                        f"{path} has sha256 {digest[:12]}, not the run's {item.sha256[:12]}; "
                        "upload the right file there before the first job"
                    )
                generations[lock_key(spec, item.name)] = stored.ref.generation
        lock = TagRunLock(
            run=config.run,
            config_sha256=config.sha256,
            image_digest=image,
            model_generations=generations,
            locked_at=self._clock(),
        )
        data = lock.model_dump_json(indent=2).encode()
        if await self._store.create(command.paths.lock, data, content_type=JSON) is None:
            raise ArchiveConflict(f"{command.paths.lock} appeared meanwhile; rerun tag")


def merge_gpu(stats: Sequence[GpuStats]) -> GpuStats | None:
    """One shard's GPU readings over its classifiers: sample-weighted means, highest peaks."""
    if not stats:
        return None
    samples = sum(item.samples for item in stats)
    weight = [item.samples / samples if samples else 1 / len(stats) for item in stats]

    def mean(values: Sequence[float]) -> float:
        return round(sum(w * v for w, v in zip(weight, values, strict=True)), 1)

    return GpuStats(
        name=stats[0].name,
        driver=stats[0].driver,
        samples=samples,
        utilisation_mean=mean([item.utilisation_mean for item in stats]),
        utilisation_p50=mean([item.utilisation_p50 for item in stats]),
        utilisation_p95=max(item.utilisation_p95 for item in stats),
        memory_max_mib=max(item.memory_max_mib for item in stats),
        power_mean_watts=mean([item.power_mean_watts for item in stats]),
    )


class ShardTagging:
    """One Batch task: tag one shard's papers, check the tags, then write them and the receipt.

    For each classifier with papers in the shard, its bundle is downloaded at the locked
    generations and checked by sha256, then the model is loaded, used and closed before the
    next; download and load count in the shard's load time.

    The tags object is created once, never replaced. If one is already there, from an attempt
    that overlapped this one or was preempted before its receipt, this attempt checks that
    object as it checks its own and writes the receipt for it, so two attempts on one shard
    always leave one tags object and a receipt that names it.
    """

    def __init__(
        self,
        *,
        store: RunStore,
        classifier: OpenClassifier,
        producer: Producer,
        clock: Callable[[], datetime],
        attempt: int = 0,
        retry_delays: Sequence[float] = TASK_RETRY_DELAYS,
    ) -> None:
        self._store = store
        self._classifier = classifier
        self._producer = producer
        self._clock = clock
        self._attempt = attempt
        self._delays = retry_delays

    async def tag_shard(self, command: TagShard) -> TagShardResult:
        began = time.monotonic()
        documents = TagDocuments(self._store, command, self._delays)
        config = command.config
        paths = command.paths
        lock = await documents.lock()
        if lock is None:
            raise RunRefused(f"{paths.lock} is missing; tasks run only from okp embeddings tag")
        if self._producer.image_digest != lock.image_digest:
            raise RunRefused(
                f"this task runs {self._producer.image_digest}, but the run is locked to "
                f"{lock.image_digest}"
            )
        state = await documents.state(command.shard, lock)
        if state.status in ("done", "empty"):
            rows = 0 if state.tags is None else state.tags.rows
            return TagShardResult(
                shard=command.shard, tags=paths.tags(command.shard), rows=rows, skipped=True
            )
        if state.status == "stale":
            raise RunRefused(
                f"shard {command.shard} has a receipt that no longer matches; a tag run never "
                "overwrites it"
            )
        source = state.input
        if state.status != "ready" or source is None:
            raise RunRefused(f"shard {command.shard} has no valid inputs")
        input_path = command.inputs.paths.input(command.shard)
        with TemporaryDirectory() as scratch:
            raw = Path(scratch) / "input.parquet"
            out = Path(scratch) / "tags.parquet"
            await retried(
                partial(
                    self._download, input_path, source.input.generation, source.input.size, raw
                ),
                self._delays,
            )
            pairs = await asyncio.to_thread(read_pairs, raw, source.id_start, source.id_stop)
            if pairs.counts() != source.rows_by_text_source or (
                pairs.empty_titles != source.empty_titles
            ):
                raise ShardInvalid(f"shard {command.shard} does not match its input receipt")
            read_seconds = time.monotonic() - began
            n, width = len(pairs.corpusids), len(config.tags)
            tokens = [0] * n
            probs = np.zeros((n, width, 3), dtype=np.float32)
            tuned = np.zeros((n, width), dtype=np.int8)
            argmax = np.zeros((n, width), dtype=np.int8)
            non_research = config.tags.index("non_research")
            kinds = pairs.kinds()
            by_source: dict[TextSource, SourceMetrics] = {}
            load_seconds = encode_seconds = 0.0
            count = 0
            device, versions = "none", {}
            gpu: list[GpuStats] = []
            calibrations: dict[InputKind, Calibration] = {}
            for spec in config.classifiers:
                rows = [i for i, kind in enumerate(kinds) if kind == spec.input_kind]
                if not rows:
                    continue
                started = time.monotonic()
                bundle = Path(scratch) / "model" / spec.classifier_id
                await self._bundle(command, lock, spec, bundle)
                chosen = calibration((bundle / "meta.json").read_bytes(), spec, config)
                calibrations[spec.input_kind] = chosen
                async with self._classifier(bundle, spec.max_tokens) as classifier:
                    loaded = time.monotonic()
                    device, versions = await classifier.device()
                    found = await _classify(classifier, config, spec, pairs, rows)
                    encoded = time.monotonic()
                    stats = await classifier.gpu_stats()
                load_seconds += loaded - started
                encode_seconds += encoded - loaded
                if stats is not None:
                    gpu.append(stats)
                lengths, logits, metrics, batches_run = found
                for row, length in zip(rows, lengths, strict=True):
                    tokens[row] = length
                by_source.update(metrics)
                count += batches_run
                p = probabilities(logits, chosen)
                probs[rows] = p
                tuned[rows] = decide(p, non_research, chosen)
                argmax[rows] = decide(p, non_research)
            for kind in TEXT_SOURCES:
                by_source.setdefault(
                    kind,
                    SourceMetrics(
                        papers=0, tokens=0, padded_tokens=0, truncated=0, encode_seconds=0.0
                    ),
                )
            created = self._clock()
            created = created.replace(microsecond=created.microsecond // 1000 * 1000)
            table = tag_table(
                config,
                pairs,
                tokens,
                probs,
                tuned,
                argmax,
                created_at=created,
                input_sha=source.input.crc32c,
            )
            await asyncio.to_thread(write_tags, table, out)
            check, problems = await asyncio.to_thread(
                check_tags, out, config, source.id_start, source.id_stop, pairs.counts(), created
            )
            if problems:
                raise ShardInvalid(f"shard {command.shard}: {'; '.join(problems[:5])}")
            upload = partial(_create_file, self._store, paths.tags(command.shard), out)
            stored = await retried(upload, self._delays)
            if stored is None:
                stored, check, created = await self._adopt(
                    command, source, pairs, calibrations, Path(scratch)
                )
        metrics = TagMetrics(
            attempt=self._attempt,
            device=device,
            versions=versions,
            read_seconds=read_seconds,
            load_seconds=load_seconds,
            encode_seconds=encode_seconds,
            write_seconds=max(
                0.0, time.monotonic() - began - read_seconds - load_seconds - encode_seconds
            ),
            wall_seconds=time.monotonic() - began,
            batches=count,
            by_text_source=by_source,
            gpu=merge_gpu(gpu),
            host_memory_max_mib=_host_memory_max_mib(),
        )
        receipt = TagReceipt(
            run=config.run,
            config_sha256=config.sha256,
            shard=command.shard,
            corpus_release=config.corpus_release,
            input_releases=source.releases,
            input=source.input,
            tags=_binding(stored),
            image_digest=lock.image_digest,
            model_generations=lock.model_generations,
            created_at=created,
            rows=table.num_rows,
            rows_by_text_source=pairs.counts(),
            check=check,
            metrics=metrics,
            producer=self._producer,
            completed_at=self._clock(),
        )
        data = receipt.model_dump_json(indent=2).encode()
        create = partial(
            self._store.create, paths.tag_receipt(command.shard), data, content_type=JSON
        )
        if await retried(create, self._delays) is None:
            # A retry after a lost reply finds its own receipt, and an overlapping attempt one
            # that differs only in its timings, producer and times; anything else is kept as
            # it is.
            path = paths.tag_receipt(command.shard)
            read = partial(read_document, self._store, path, TagReceipt)
            found = await retried(read, self._delays)
            other = None if found is None else found[0]
            if other is None or _invariant(other) != _invariant(receipt):
                raise ArchiveConflict(
                    f"{paths.tag_receipt(command.shard)} appeared meanwhile; it is kept as it is"
                )
            if other != receipt:
                return TagShardResult(
                    shard=command.shard,
                    tags=paths.tags(command.shard),
                    rows=other.rows,
                    skipped=True,
                )
        return TagShardResult(
            shard=command.shard, tags=paths.tags(command.shard), rows=table.num_rows, skipped=False
        )

    async def _adopt(
        self,
        command: TagShard,
        source: InputReceipt,
        pairs: ShardPairs,
        calibrations: Mapping[InputKind, Calibration],
        scratch: Path,
    ) -> tuple[StoredObject, TagCheck, datetime]:
        """The tags object another attempt created, checked as this attempt checks its own.

        It must also come from this run and exactly this input: its metadata names the run,
        config, input run and input object, and its rows are the input's papers in order. Both
        decisions are recomputed from its probabilities.
        """
        path = command.paths.tags(command.shard)
        current = await retried(partial(self._store.stat, path), self._delays)
        if current is None:
            raise ArchiveConflict(f"{path} was there a moment ago and is gone; rerun the shard")
        file = scratch / "existing.parquet"
        generation = current.ref.generation
        await retried(partial(self._download, path, generation, current.size, file), self._delays)
        repair = (
            f"; no receipt names it, so delete that generation (gcloud storage rm "
            f"{path}#{generation}) and run the shard again"
        )
        config = command.config
        try:
            problems = await asyncio.to_thread(
                check_origin, file, config, pairs, source.input.crc32c
            )
            created = await asyncio.to_thread(_created_at, file)
            check, found = await asyncio.to_thread(
                check_tags, file, config, source.id_start, source.id_stop, pairs.counts(), created
            )
            problems += found
            if not problems:
                problems = await asyncio.to_thread(check_decisions, file, config, calibrations)
        # Unreadable: as if it failed its check.
        except (KeyError, ValueError, TypeError, OSError, pa.ArrowException) as exc:
            raise ShardInvalid(f"{path} is not a tags file of this run: {exc}{repair}") from None
        if problems:
            raise ShardInvalid(f"{path} fails its check: {'; '.join(problems[:5])}{repair}")
        return current, check, created

    async def _bundle(
        self, command: TagShard, lock: TagRunLock, spec: ClassifierSpec, into: Path
    ) -> None:
        """Every file of one bundle at its locked generation, checked against the run's sha256."""
        for item in spec.files:
            generation = lock.model_generations.get(lock_key(spec, item.name))
            if generation is None:
                raise RunRefused(f"the run lock pins no generation of {lock_key(spec, item.name)}")
            file = into / item.name
            file.parent.mkdir(parents=True, exist_ok=True)
            path = command.paths.model(spec.classifier_id, item.name)
            await retried(partial(self._download, path, generation, item.size, file), self._delays)
            digest = await asyncio.to_thread(_sha256, file)
            if digest != item.sha256:
                raise EncoderUnavailable(f"{path} has sha256 {digest[:12]}, not the run's")

    async def _download(self, path: ObjectPath, generation: int, size: int, file: Path) -> None:
        """That generation of the object; a retry starts the file over."""
        stream = await self._store.open_read(ObjectRef(path=path, generation=generation))
        got = 0
        with file.open("wb") as sink:
            async with aclosing(stream.chunks) as chunks:
                async for chunk in chunks:
                    got += len(chunk)
                    sink.write(chunk)
        if got != size:
            raise ShardInvalid(f"{path} has {got} bytes, expected {size}")


def _invariant(receipt: TagReceipt) -> dict[str, object]:
    """What two attempts' receipts for one shard's one tags object must agree on."""
    return receipt.model_dump(
        include={
            "run",
            "config_sha256",
            "shard",
            "corpus_release",
            "input_releases",
            "input",
            "tags",
            "image_digest",
            "model_generations",
            "created_at",
            "rows",
            "rows_by_text_source",
            "check",
        }
    )


async def _create_file(store: RunStore, path: ObjectPath, file: Path) -> StoredObject | None:
    """Upload a local Parquet file only if no object is at ``path``; None if one is."""
    size = (await asyncio.to_thread(file.stat)).st_size

    async def chunks() -> AsyncGenerator[bytes, None]:
        sent = 0
        with file.open("rb") as source:
            while block := await asyncio.to_thread(source.read, UPLOAD_CHUNK):
                sent += len(block)
                yield block
        body.completed = sent == size

    body = CheckedStream(size=size, chunks=chunks())
    return await store.create_from_stream(path, body, content_type=PARQUET)


def _host_memory_max_mib() -> float:
    """This process's peak resident memory so far; Linux counts it in KiB."""
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)


def _created_at(file: Path) -> datetime:
    """The created time a tags file's metadata records, which its every row repeats."""
    metadata = pq.read_schema(file).metadata or {}  # pyright: ignore[reportUnknownMemberType]
    return datetime.fromisoformat(metadata[b"created_at"].decode())


async def _stored_sha256(store: RunStore, stored: StoredObject) -> str:
    """sha256 of exactly that generation of the object, read as a stream."""
    digest = hashlib.sha256()
    source = await store.open_read(stored.ref)
    got = 0
    async with aclosing(source.chunks) as chunks:
        async for chunk in chunks:
            got += len(chunk)
            digest.update(chunk)
    if got != stored.size:
        raise ShardInvalid(f"{stored.ref.path} has {got} bytes, expected {stored.size}")
    return digest.hexdigest()


def _sha256(file: Path) -> str:
    digest = hashlib.sha256()
    with file.open("rb") as source:
        for block in iter(lambda: source.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


async def _classify(
    classifier: ArchetypeClassifier,
    config: TagRunConfig,
    spec: ClassifierSpec,
    pairs: ShardPairs,
    rows: Sequence[int],
) -> tuple[list[int], npt.NDArray[np.float32], dict[TextSource, SourceMetrics], int]:
    """One classifier's papers, each text source on its own and length-bucketed.

    Each source's speed is measured apart. Returns tokens and logits in the order of ``rows``.
    """
    position = {row: index for index, row in enumerate(rows)}
    tokens = [0] * len(rows)
    logits = np.zeros((len(rows), len(config.tags), 3), dtype=np.float32)
    metrics: dict[TextSource, SourceMetrics] = {}
    count = 0
    titled = spec.input_kind == "title_only"
    for kind in TEXT_SOURCES:
        members = [row for row in rows if pairs.sources[row] == kind]
        if not members:
            continue
        started = time.monotonic()
        titles = [pairs.titles[row] for row in members]
        abstracts = None if titled else [pairs.abstracts[row] for row in members]
        lengths = await classifier.count_tokens(titles, abstracts)
        used = padded = 0
        for group in batches(lengths, spec.max_tokens, config.max_batch_tokens):
            chosen = [members[index] for index in group]
            found = await classifier.logits(
                [pairs.titles[row] for row in chosen],
                None if titled else [pairs.abstracts[row] for row in chosen],
            )
            if found.shape != (len(chosen), len(config.tags), 3):
                raise EncoderUnavailable(f"the classifier returned shape {found.shape}")
            logits[[position[row] for row in chosen]] = found
            capped = [min(lengths[index], spec.max_tokens) for index in group]
            used += sum(capped)
            padded += max(capped) * len(capped)
            count += 1
        for row, length in zip(members, lengths, strict=True):
            tokens[position[row]] = length
        metrics[kind] = SourceMetrics(
            papers=len(members),
            tokens=used,
            padded_tokens=padded,
            truncated=sum(length > spec.max_tokens for length in lengths),
            encode_seconds=time.monotonic() - started,
        )
    return tokens, logits, metrics, count


class TagReport:
    def __init__(self, store: RunStore, jobs: TagJobs, clock: Callable[[], datetime]) -> None:
        self._store = store
        self._jobs = jobs
        self._clock = clock

    async def report(self, command: ReportTags) -> ReportResult:
        """Sum the selected shards' tag receipts and project the whole plan from them."""
        documents = TagDocuments(self._store, command)
        plan = await documents.plan()
        lock = await documents.lock()
        selected = _selected(command.shards, plan)
        states = await documents.states(selected, lock)
        jobs = [await self._jobs.describe(name) for name in command.jobs]
        summary = summarise_tags(command.config, plan, selected, states)
        summary["jobs"] = [job.model_dump(mode="json") for job in jobs]
        summary["image_digest"] = None if lock is None else lock.image_digest
        summary["written_at"] = self._clock().isoformat()
        json_path = command.paths.report(f"{command.name}.json")
        markdown_path = command.paths.report(f"{command.name}.md")
        await self._store.replace(
            json_path, json.dumps(summary, indent=2).encode(), content_type=JSON
        )
        await self._store.replace(
            markdown_path, tag_markdown(command.name, summary).encode(), content_type=MARKDOWN
        )
        return ReportResult(
            json_path=json_path,
            markdown_path=markdown_path,
            shards_done=sum(state.status == "done" for state in states),
            shards_selected=len(selected),
            papers=cast(int, summary["papers"]),
            papers_per_second=cast(float | None, summary["papers_per_second"]),
        )


def summarise_tags(
    config: TagRunConfig, plan: ShardPlan, selected: Sequence[int], states: Sequence[TagState]
) -> dict[str, object]:
    """Counts, speeds, per-classifier tags and unsure shares, and projections, from receipts."""
    receipts = [state.tags for state in states if state.tags is not None]
    papers = sum(receipt.rows for receipt in receipts)
    wall = sum(receipt.metrics.wall_seconds for receipt in receipts)
    sources: dict[str, dict[str, float | int | None]] = {}
    for kind in TEXT_SOURCES:
        parts = [receipt.metrics.by_text_source[kind] for receipt in receipts]
        count = sum(part.papers for part in parts)
        seconds = sum(part.encode_seconds for part in parts)
        sources[kind] = {
            "papers": count,
            "encode_seconds": round(seconds, 1),
            "papers_per_second": round(count / seconds, 1) if seconds else None,
            "truncated": sum(part.truncated for part in parts),
        }
    classifiers: dict[str, dict[str, object]] = {}
    for spec in config.classifiers:
        uses = [r.check.classifiers[spec.classifier_id] for r in receipts]
        rows = sum(use.rows for use in uses)
        unsure = sum(use.unsure for use in uses)
        classifiers[spec.classifier_id] = {
            "input_kind": spec.input_kind,
            "weights_sha256": spec.weights_sha256,
            "calibration_sha256": spec.calibration_sha256,
            "papers": rows,
            "unsure": unsure,
            "unsure_share": round(unsure / rows, 4) if rows else None,
            "mains_argmax": {
                tag: sum(use.mains_argmax.get(tag, 0) for use in uses) for tag in config.tags
            },
        }
    per_paper = wall / papers if papers else None
    memory = [
        receipt.metrics.host_memory_max_mib
        for receipt in receipts
        if receipt.metrics.host_memory_max_mib is not None
    ]
    return {
        "run": config.run,
        "config_sha256": config.sha256,
        "corpus_release": config.corpus_release,
        "shards_selected": len(selected),
        "shards_done": len(receipts),
        "shards_empty": sum(state.status == "empty" for state in states),
        "shards_stale": sum(state.status == "stale" for state in states),
        "papers": papers,
        "wall_seconds": round(wall, 1),
        "load_seconds": round(sum(receipt.metrics.load_seconds for receipt in receipts), 1),
        "papers_per_second": round(papers / wall, 1) if wall else None,
        "wall_seconds_max": max((r.metrics.wall_seconds for r in receipts), default=None),
        "host_memory_max_mib": max(memory, default=None),
        "gpu_memory_max_mib": max(
            (r.metrics.gpu.memory_max_mib for r in receipts if r.metrics.gpu), default=None
        ),
        "by_text_source": sources,
        "classifiers": classifiers,
        "attempts_after_preemption": sum(receipt.metrics.attempt for receipt in receipts),
        "plan_papers": plan.total,
        "projected_task_hours_for_plan": (
            round(per_paper * plan.total / 3600, 1) if per_paper else None
        ),
        "note": (
            "Task hours count the time inside tasks, bundle downloads and model loads included; "
            "VM boots and image pulls come on top. Billed cost: Cloud Billing filtered on the "
            "label okp-run."
        ),
    }


def tag_markdown(name: str, summary: dict[str, object]) -> str:
    lines = [f"# Tag run {summary['run']}: report {name}", ""]
    for key in (
        "corpus_release",
        "image_digest",
        "shards_selected",
        "shards_done",
        "shards_empty",
        "shards_stale",
        "papers",
        "wall_seconds",
        "load_seconds",
        "papers_per_second",
        "wall_seconds_max",
        "host_memory_max_mib",
        "gpu_memory_max_mib",
        "attempts_after_preemption",
        "plan_papers",
        "projected_task_hours_for_plan",
    ):
        lines.append(f"- {key}: {summary[key]}")
    lines += ["", "| text source | papers | papers/s | truncated |", "|---|---|---|---|"]
    for kind, figures in cast(dict[str, dict[str, object]], summary["by_text_source"]).items():
        lines.append(
            f"| {kind} | {figures['papers']} | {figures['papers_per_second']} | "
            f"{figures['truncated']} |"
        )
    lines += ["", "| classifier | input kind | papers | unsure |", "|---|---|---|---|"]
    for cid, figures in cast(dict[str, dict[str, object]], summary["classifiers"]).items():
        lines.append(
            f"| {cid} | {figures['input_kind']} | {figures['papers']} | {figures['unsure']} |"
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


def receipt_problems(config: TagRunConfig, state: TagState) -> list[str]:
    """What a validation finds wrong with one shard, from its input and tag receipts alone."""
    shard, done, source = f"shard {state.shard}", state.tags, state.input
    if source is None:
        return [f"{shard}: {state.status}, no current tags"]
    problems: list[str] = []
    if source.shard != state.shard:
        problems.append(f"{shard}: its input receipt is shard {source.shard}'s")
    if source.rows != source.empty_titles + sum(source.rows_by_text_source.values()):
        problems.append(f"{shard}: input receipt rows disagree with its counts")
    if state.status == "empty":
        return problems
    if state.status != "done" or done is None:
        return [*problems, f"{shard}: {state.status}, no current tags"]
    if done.shard != state.shard:
        problems.append(f"{shard}: its tag receipt is shard {done.shard}'s")
    if done.input_releases != source.releases:
        problems.append(f"{shard}: input releases disagree")
    if done.rows_by_text_source != source.rows_by_text_source:
        problems.append(f"{shard}: rows by text source disagree")
    if done.rows != sum(source.rows_by_text_source.values()):
        problems.append(f"{shard}: {done.rows} rows, inputs say otherwise")
    if done.corpus_release != config.corpus_release:
        problems.append(f"{shard}: corpus release {done.corpus_release}")
    kinds = {
        "title_abstract": done.rows_by_text_source.get("s2_abstract", 0)
        + done.rows_by_text_source.get("openalex_abstract", 0),
        "title_only": done.rows_by_text_source.get("title_only", 0),
    }
    if done.check.probability_sum_error_max > MAX_SUM_ERROR:
        worst = done.check.probability_sum_error_max
        problems.append(f"{shard}: probabilities sum to 1 within {worst:.2e}")
    unknown = set(done.check.classifiers) - {spec.classifier_id for spec in config.classifiers}
    if unknown:
        problems.append(f"{shard}: tagged by {', '.join(sorted(unknown))} too")
    for spec in config.classifiers:
        use = done.check.classifiers.get(spec.classifier_id)
        if use is None or (use.weights_sha256, use.calibration_sha256) != (
            spec.weights_sha256,
            spec.calibration_sha256,
        ):
            problems.append(f"{shard}: {spec.classifier_id} differs")
        if use is not None and use.rows != kinds[spec.input_kind]:
            problems.append(f"{shard}: {spec.classifier_id} rows disagree")
    return problems


class TagValidation:
    def __init__(self, store: RunStore, clock: Callable[[], datetime]) -> None:
        self._store = store
        self._clock = clock

    async def validate(self, command: ValidateTags) -> ValidateResult:
        """Check the selected shards from their receipts alone, without downloading tags."""
        documents = TagDocuments(self._store, command)
        config = command.config
        plan = await documents.plan()
        lock = await documents.lock()
        selected = _selected(command.shards, plan)
        await register_reader(self._store, command, self._clock())  # for a run tagged before this
        states = await documents.states(selected, lock)
        failures: list[str] = []
        checks: list[TagValidationCheck] = []
        for state in states:
            problems = receipt_problems(config, state)
            failures += problems
            if state.status == "empty" and not problems:
                checks.append(TagValidationCheck(shard=state.shard, status="empty"))
            done = state.tags
            if state.status != "done" or done is None:
                continue
            checks.append(
                TagValidationCheck(
                    shard=state.shard,
                    status="done",
                    tags_generation=done.tags.generation,
                    rows=done.rows,
                    unsure=sum(use.unsure for use in done.check.classifiers.values()),
                    non_research=done.check.non_research,
                    probability_sum_error_max=done.check.probability_sum_error_max,
                )
            )
        passed = not failures
        report = TagValidationReport(
            run=config.run,
            config_sha256=config.sha256,
            corpus_release=config.corpus_release,
            shards=selected,
            passed=passed,
            failures=tuple(failures),
            checks=tuple(checks),
            written_at=self._clock(),
        )
        path = command.paths.report(f"validation-{command.name}.json")
        data = report.model_dump_json(indent=2).encode()
        await self._store.replace(path, data, content_type=JSON)
        return ValidateResult(
            report=path, shards=len(selected), passed=passed, failures=tuple(failures[:50])
        )


__all__ = [
    "ShardTagging",
    "TagDocuments",
    "TagReport",
    "TagState",
    "TagSubmission",
    "TagValidation",
    "lock_key",
    "merge_gpu",
    "receipt_problems",
]
