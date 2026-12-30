"""Deleting an embedding run's exported text, once nothing needs it any more.

It reads both the embedding run's documents and those of every tag run that reads its text,
so it lives apart from either.
"""

from __future__ import annotations

from dataclasses import dataclass

from openknowledge_contracts.manifests import ObjectPath
from openknowledge_core.embedding_runs.commands import CleanupInputs, CleanupResult, TagCommand
from openknowledge_core.embedding_runs.errors import RunRefused, ShardInvalid
from openknowledge_core.embedding_runs.models import (
    TAG_RUNS,
    ShardPlan,
    TagRunConfig,
    TagRunLock,
    TagValidationReport,
)
from openknowledge_core.embedding_runs.ports import RunStore
from openknowledge_core.embedding_runs.service import (
    RunDocuments,
    ShardState,
    bounded,
    read_document,
    require_validated,
)
from openknowledge_core.embedding_runs.tagging import (
    TagDocuments,
    TagState,
    receipt_problems,
    tag_readers,
)


@dataclass(frozen=True)
class _TagRun:
    """A tag run that reads the text, with what its full validation recorded of each shard."""

    documents: TagDocuments
    lock: TagRunLock | None
    report: ObjectPath
    checked: dict[int, tuple[str, int | None, int | None]]
    again: str

    def problem(self, state: TagState) -> str | None:
        """Why the shard's text must stay: it changed since the validation, or fails it now."""
        run, done = self.documents.config.run, state.tags
        seen = (state.status, done and done.tags.generation, done and done.rows)
        if self.checked.get(state.shard) != seen:
            return (
                f"tag run {run}'s shard {state.shard} is {state.status} and changed since "
                f"{self.report}"
            )
        problems = receipt_problems(self.documents.config, state)
        if problems:
            return (
                f"tag run {run}'s receipts no longer pass the checks of {self.report}: "
                f"{'; '.join(problems)}"
            )
        return None

    async def problem_now(self, shard: int) -> str | None:
        try:
            return self.problem(await self.documents.state(shard, self.lock))
        except (RunRefused, ShardInvalid) as exc:
            return str(exc)


class InputCleanup:
    def __init__(self, store: RunStore) -> None:
        self._store = store

    async def cleanup(self, command: CleanupInputs) -> CleanupResult:
        """Delete every shard's exported text, keeping the receipts, after a full validation.

        A tag run that reads this run's text must have passed its own full validation of the
        same name first, and its shards must still be as that validation found them:
        ``export`` skips finished shards, so text deleted too early would not come back, and
        the tag run could not finish. Checking every shard takes a while, so each one's tags
        are checked once more right before its own text is deleted.
        """
        documents = RunDocuments(self._store, command)
        plan = await documents.plan()
        tag_runs = [
            await self._tagged(command, tag_run, plan)
            for tag_run in sorted(TAG_RUNS.values(), key=lambda config: config.run)
            if tag_run.input_run == command.run
        ]
        lock = await documents.lock()
        image = None if lock is None else lock.image_digest
        states = await documents.states(range(plan.shards), image)
        await require_validated(
            self._store, command, command.validation, plan.shards, states, require_inputs=True
        )
        await self._only_known_readers(command, {run.documents.config.run for run in tag_runs})
        stopped: list[str] = []

        async def delete(state: ShardState) -> bool:
            source = state.input
            if source is None or not state.present:
                return False
            for tag_run in tag_runs:
                if stopped:
                    return False
                problem = await tag_run.problem_now(state.shard)
                if problem is not None:
                    stopped.append(f"{problem}; {tag_run.again}")
            if stopped:
                return False
            return await self._store.delete(
                command.paths.input(state.shard), source.input.generation
            )

        deleted = sum(await bounded(states, delete))
        if stopped:
            raise RunRefused(
                f"{stopped[0]}. That shard's text is kept; the cleanup stopped after deleting the "
                f"text of {deleted} shards whose tags had just passed. Run cleanup-inputs again "
                "after that validation"
            )
        return CleanupResult(deleted=deleted, kept_receipts=plan.shards)

    async def _only_known_readers(self, command: CleanupInputs, known: set[str]) -> None:
        """Refuse if a registered tag run is one this image has no config for, so cannot check."""
        for reader, stored in await tag_readers(self._store, command.paths):
            if reader.run not in known:
                raise RunRefused(
                    f"tag run {reader.run} reads this run's text, says {stored.ref.path}, but this "
                    "image does not know it and cannot check it; run cleanup-inputs from an image "
                    "that does. If nothing needs that tag run any more, delete its entry: "
                    f"gcloud storage rm {stored.ref.path}#{stored.ref.generation}"
                )

    async def _tagged(
        self, command: CleanupInputs, tag_run: TagRunConfig, plan: ShardPlan
    ) -> _TagRun:
        """Refuse unless the tag run's full validation passed and would still pass unchanged.

        Every shard's receipts go through that validation's own checks again, and its status,
        tags object and rows must be those the report recorded.
        """
        tags = TagDocuments(self._store, TagCommand(bucket=command.bucket, run=tag_run.run))
        path = tags.paths.report(f"validation-{command.validation}.json")
        validate = (
            f"run okp embeddings tag-validate --run {tag_run.run} --shards all "
            f"--name {command.validation}"
        )
        try:
            found = await read_document(self._store, path, TagValidationReport)
        except ShardInvalid:  # damaged or edited, which another validation repairs
            found = None
        if found is None or not found[0].covers(tag_run, plan.shards):
            raise RunRefused(
                f"tag run {tag_run.run} still reads this run's text: {path} is missing, failed "
                f"or damaged, or does not cover every shard; {validate} first"
            )
        checked = {
            check.shard: (check.status, check.tags_generation, check.rows)
            for check in found[0].checks
        }
        reader = _TagRun(tags, await tags.lock(), path, checked, f"{validate} again")
        for state in await tags.states(range(plan.shards), reader.lock):
            problem = reader.problem(state)
            if problem is not None:
                raise RunRefused(f"{problem}; {reader.again}")
        return reader


__all__ = ["InputCleanup"]
