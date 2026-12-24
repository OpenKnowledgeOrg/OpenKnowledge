"""Tag runs: archetype tags for every paper from an embedding run's exported text.

A tag run reads ``embeddings/<input run>/plan.json`` and ``inputs/``, and writes only under
``embeddings/<tag run>/``: ``run.json`` (the lock), ``model/`` (the classifier bundle, uploaded
by hand), ``tags/`` (one ``ok-arch-v2`` shard and its receipt per input shard) and
``reports/``. Every step skips what a valid receipt already covers, as embedding does, so the
same batch ledger works: rerunning a range never redoes a shard.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import time
from collections.abc import Callable, Sequence
from contextlib import AbstractAsyncContextManager, aclosing
from dataclasses import dataclass
from datetime import datetime
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal, cast

import numpy as np
import numpy.typing as npt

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
    PROVENANCE,
    TEXT_SOURCES,
    InputReceipt,
    ObjectBinding,
    ShardMetrics,
    ShardPlan,
    SourceMetrics,
    TagJob,
    TagReceipt,
    TagRunConfig,
    TagRunLock,
    TextSource,
    select_shards,
)
from openknowledge_core.embedding_runs.ports import ArchetypeClassifier, RunStore, TagJobs
from openknowledge_core.embedding_runs.service import (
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
    ShardPairs,
    calibrations,
    check_tags,
    decide,
    probabilities,
    read_pairs,
    tag_table,
    write_tags,
)
from openknowledge_core.ingestion.errors import ArchiveConflict
from openknowledge_core.ingestion.exports import retried
from openknowledge_core.ingestion.models import StoredObject

type OpenClassifier = Callable[[Path], AbstractAsyncContextManager[ArchetypeClassifier]]
type TagStatus = Literal["done", "empty", "ready", "missing"]


def _binding(stored: StoredObject) -> ObjectBinding:
    return ObjectBinding(generation=stored.ref.generation, size=stored.size, crc32c=stored.crc32c)


@dataclass(frozen=True)
class TagState:
    """Where one shard stands for a tag run, from both runs' receipts.

    ``done``: tags of its current input exist. ``empty``: its input has no text. ``ready``: its
    input is there, tags not. ``missing``: no input receipt, or the input was cleaned up.
    """

    shard: int
    input: InputReceipt | None
    tags: TagReceipt | None
    present: bool

    @property
    def status(self) -> TagStatus:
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
        tags = await self._read(self.paths.tag_receipt(shard), TagReceipt)
        if tags is not None:
            if lock is not None and (
                tags.image_digest != lock.image_digest
                or tags.model_generations != lock.model_generations
            ):
                raise RunRefused(
                    f"shard {shard} was tagged with {tags.image_digest} and other model objects "
                    "than the run's lock"
                )
            current = await self._stat(self.paths.tags(shard))
            if tags.input != source.input or current is None or _binding(current) != tags.tags:
                tags = None
        return TagState(shard, source, tags, present)

    async def states(self, shards: Sequence[int], lock: TagRunLock | None) -> list[TagState]:
        return await bounded(shards, partial(self.state, lock=lock))

    async def write(self, path: ObjectPath, data: bytes, content_type: str = JSON) -> None:
        await retried(
            partial(self.store.replace, path, data, content_type=content_type), self.delays
        )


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
        each file is there with its pinned size; tasks then read exactly those objects.
        """
        documents = TagDocuments(self._store, command)
        config = command.config
        plan = await documents.plan()
        selected = select_shards(command.shards, plan.shards, plan.pilot)
        active = await self._jobs.active_tag_jobs(config.run)
        if active:
            raise RunRefused(f"{', '.join(active)} of this tag run is still active; wait for it")
        lock = await documents.lock()
        image = self._image(lock, command)
        states = await documents.states(selected, lock)
        todo = [state.shard for state in states if state.status == "ready"]
        without = [state.shard for state in states if state.status == "missing"]
        if without:
            listed = ", ".join(map(str, without[:20])) + (" …" if len(without) > 20 else "")
            raise RunRefused(
                f"{len(without)} selected shards have no exported text of {config.input_run} "
                f"({listed}); export them there first, and run its cleanup-inputs only after "
                "this tag run is validated"
            )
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
            pilot = set(plan.pilot)
            job = TagJob(
                run=config.run,
                bucket=command.bucket,
                shards=tuple(todo),
                image_digest=image,
                phase="pilot" if all(shard in pilot for shard in todo) else "rest",
            )
            name = await self._jobs.submit_tag(job)
        return TagResult(
            job=name,
            submitted=tuple(todo),
            done=sum(state.status == "done" for state in states),
            empty=sum(state.status == "empty" for state in states),
            worst_vm_hours=round(worst, 2),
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
        for item in config.model_files:
            stored = await self._store.stat(command.paths.model(item.name))
            if stored is None or stored.size != item.size:
                raise RunRefused(
                    f"{command.paths.model(item.name)} is missing or not {item.size} bytes; "
                    "upload the bundle first"
                )
            generations[item.name] = stored.ref.generation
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


class ShardTagging:
    """One Batch task: tag one shard's papers, check the tags, then write them and the receipt.

    The bundle is downloaded at its locked generations and checked by sha256, and the model is
    loaded, only for a shard that needs it; both count in the shard's load time.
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
        source = state.input
        if state.status != "ready" or source is None:
            raise RunRefused(f"shard {command.shard} has no valid inputs")
        input_path = command.inputs.paths.input(command.shard)
        with TemporaryDirectory() as scratch:
            raw = Path(scratch) / "input.parquet"
            out = Path(scratch) / "tags.parquet"
            bundle = Path(scratch) / "model"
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
            await self._bundle(command, lock, bundle)
            kinds = calibrations((bundle / "meta.json").read_bytes(), config)
            async with self._classifier(bundle) as classifier:
                loaded = time.monotonic()
                device, versions = await classifier.device()
                tokens, logits, by_source, count = await _classify(classifier, config, pairs)
                encoded = time.monotonic()
                gpu = await classifier.gpu_stats()
            probs = np.zeros_like(logits)
            tuned = np.zeros(logits.shape[:2], dtype=np.int8)
            argmax = np.zeros(logits.shape[:2], dtype=np.int8)
            non_research = config.tags.index("non_research")
            for kind, calibration in kinds.items():
                rows = [i for i, s in enumerate(pairs.sources) if PROVENANCE[s][0] == kind]
                if rows:
                    p = probabilities(logits[rows], calibration)
                    probs[rows] = p
                    tuned[rows] = decide(p, non_research, calibration)
                    argmax[rows] = decide(p, non_research)
            table = tag_table(
                config, pairs, tokens, probs, tuned, argmax, input_sha=source.input.crc32c
            )
            await asyncio.to_thread(write_tags, table, out)
            check, problems = await asyncio.to_thread(
                check_tags, out, config, source.id_start, source.id_stop, pairs.counts()
            )
            if problems:
                raise ShardInvalid(f"shard {command.shard}: {'; '.join(problems[:5])}")
            upload = partial(
                self._store.replace_file, paths.tags(command.shard), out, content_type=PARQUET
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
        receipt = TagReceipt(
            run=config.run,
            config_sha256=config.sha256,
            shard=command.shard,
            input=source.input,
            tags=_binding(stored),
            image_digest=lock.image_digest,
            model_generations=lock.model_generations,
            calibration_sha256=config.calibration_sha256,
            rows=table.num_rows,
            rows_by_text_source=pairs.counts(),
            check=check,
            metrics=metrics,
            producer=self._producer,
            completed_at=self._clock(),
        )
        await documents.write(
            paths.tag_receipt(command.shard), receipt.model_dump_json(indent=2).encode()
        )
        return TagShardResult(
            shard=command.shard, tags=paths.tags(command.shard), rows=table.num_rows, skipped=False
        )

    async def _bundle(self, command: TagShard, lock: TagRunLock, into: Path) -> None:
        """Every bundle file at its locked generation, each checked against the run's sha256."""
        for item in command.config.model_files:
            generation = lock.model_generations.get(item.name)
            if generation is None:
                raise RunRefused(f"the run lock pins no generation of {item.name}")
            file = into / item.name
            file.parent.mkdir(parents=True, exist_ok=True)
            path = command.paths.model(item.name)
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


def _sha256(file: Path) -> str:
    digest = hashlib.sha256()
    with file.open("rb") as source:
        for block in iter(lambda: source.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


async def _classify(
    classifier: ArchetypeClassifier, config: TagRunConfig, pairs: ShardPairs
) -> tuple[list[int], npt.NDArray[np.float32], dict[TextSource, SourceMetrics], int]:
    """Each text source on its own, length-bucketed, so its speed is measured apart."""
    tokens = [0] * len(pairs.corpusids)
    logits = np.zeros((len(pairs.corpusids), len(config.tags), 3), dtype=np.float32)
    metrics: dict[TextSource, SourceMetrics] = {}
    count = 0
    for kind in TEXT_SOURCES:
        members = [index for index, source in enumerate(pairs.sources) if source == kind]
        titled = kind == "title_only"
        started = time.monotonic()
        titles = [pairs.titles[index] for index in members]
        abstracts = None if titled else [pairs.abstracts[index] for index in members]
        lengths = await classifier.count_tokens(titles, abstracts)
        used = padded = 0
        for group in batches(lengths, config.max_tokens, config.max_batch_tokens):
            rows = [members[index] for index in group]
            found = await classifier.logits(
                [pairs.titles[row] for row in rows],
                None if titled else [pairs.abstracts[row] for row in rows],
            )
            if found.shape != (len(rows), len(config.tags), 3):
                raise EncoderUnavailable(f"the classifier returned shape {found.shape}")
            logits[rows] = found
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
        selected = select_shards(command.shards, plan.shards, plan.pilot)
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
    """Counts, speeds, main-tag shares and projections of the done shards, from receipts."""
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
    mains = {
        kind: {
            tag: sum(receipt.check.mains.get(kind, {}).get(tag, 0) for receipt in receipts)
            for tag in config.tags
        }
        for kind in TEXT_SOURCES
    }
    per_paper = wall / papers if papers else None
    return {
        "run": config.run,
        "config_sha256": config.sha256,
        "model_name": config.model_name,
        "calibration_sha256": config.calibration_sha256,
        "shards_selected": len(selected),
        "shards_done": len(receipts),
        "shards_empty": sum(state.status == "empty" for state in states),
        "papers": papers,
        "wall_seconds": round(wall, 1),
        "load_seconds": round(sum(receipt.metrics.load_seconds for receipt in receipts), 1),
        "papers_per_second": round(papers / wall, 1) if wall else None,
        "by_text_source": sources,
        "mains_by_text_source": mains,
        "attempts_after_preemption": sum(receipt.metrics.attempt for receipt in receipts),
        "plan_papers": plan.total,
        "projected_task_hours_for_plan": (
            round(per_paper * plan.total / 3600, 1) if per_paper else None
        ),
        "note": (
            "Task hours count the time inside tasks, model download and load included; VM boots "
            "and image pulls come on top. Billed cost: Cloud Billing filtered on the label okp-run."
        ),
    }


def tag_markdown(name: str, summary: dict[str, object]) -> str:
    lines = [f"# Tag run {summary['run']}: report {name}", ""]
    for key in (
        "model_name",
        "calibration_sha256",
        "image_digest",
        "shards_selected",
        "shards_done",
        "shards_empty",
        "papers",
        "wall_seconds",
        "load_seconds",
        "papers_per_second",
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
    jobs = cast(list[dict[str, object]], summary.get("jobs", []))
    if jobs:
        lines += ["", "| job | state | tasks | run seconds |", "|---|---|---|---|"]
        for job in jobs:
            lines.append(
                f"| {job['name']} | {job['state']} | {job['tasks']} | {job['run_seconds']} |"
            )
    lines += ["", str(summary["note"]), ""]
    return "\n".join(lines)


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
        selected = select_shards(command.shards, plan.shards, plan.pilot)
        states = await documents.states(selected, lock)
        failures: list[str] = []
        checks: list[dict[str, object]] = []
        for state in states:
            if state.status == "empty":
                checks.append({"shard": state.shard, "status": "empty"})
                continue
            done, source = state.tags, state.input
            if state.status != "done" or done is None or source is None:
                failures.append(f"shard {state.shard}: {state.status}, no current tags")
                continue
            if done.rows_by_text_source != source.rows_by_text_source:
                failures.append(f"shard {state.shard}: rows by text source disagree")
            if done.rows != sum(source.rows_by_text_source.values()):
                failures.append(f"shard {state.shard}: {done.rows} rows, inputs say otherwise")
            if done.calibration_sha256 != config.calibration_sha256:
                failures.append(f"shard {state.shard}: another calibration")
            checks.append(
                {
                    "shard": state.shard,
                    "status": "done",
                    "tags_generation": done.tags.generation,
                    "rows": done.rows,
                    "non_research": done.check.non_research,
                    "probability_sum_error_max": done.check.probability_sum_error_max,
                }
            )
        passed = not failures
        report = {
            "run": config.run,
            "config_sha256": config.sha256,
            "shards": list(selected),
            "passed": passed,
            "failures": failures,
            "checks": checks,
            "written_at": self._clock().isoformat(),
        }
        path = command.paths.report(f"validation-{command.name}.json")
        await self._store.replace(path, json.dumps(report, indent=2).encode(), content_type=JSON)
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
]
