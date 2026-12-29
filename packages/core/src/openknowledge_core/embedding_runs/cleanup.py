"""Deleting an embedding run's exported text, once nothing needs it any more.

It reads both the embedding run's documents and those of every tag run that reads its text,
so it lives apart from either.
"""

from __future__ import annotations

from openknowledge_core.embedding_runs.commands import CleanupInputs, CleanupResult, TagCommand
from openknowledge_core.embedding_runs.errors import RunRefused, ShardInvalid
from openknowledge_core.embedding_runs.models import (
    TAG_RUNS,
    ShardPlan,
    TagRunConfig,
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
from openknowledge_core.embedding_runs.tagging import TagDocuments, receipt_problems


class InputCleanup:
    def __init__(self, store: RunStore) -> None:
        self._store = store

    async def cleanup(self, command: CleanupInputs) -> CleanupResult:
        """Delete every shard's exported text, keeping the receipts, after a full validation.

        A tag run that reads this run's text must have passed its own full validation of the
        same name first, and its shards must still be as that validation found them:
        ``export`` skips finished shards, so text deleted too early would not come back, and
        the tag run could not finish.
        """
        documents = RunDocuments(self._store, command)
        plan = await documents.plan()
        for tag_run in sorted(TAG_RUNS.values(), key=lambda config: config.run):
            if tag_run.input_run == command.run:
                await self._tagged(command, tag_run, plan)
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

    async def _tagged(self, command: CleanupInputs, tag_run: TagRunConfig, plan: ShardPlan) -> None:
        """Refuse unless the tag run's full validation passed and would still pass unchanged.

        Every shard's receipts go through that validation's own checks again, and its status,
        tags object and rows must be those the report recorded.
        """
        tags = TagDocuments(self._store, TagCommand(bucket=command.bucket, run=tag_run.run))
        path = tags.paths.report(f"validation-{command.validation}.json")
        try:
            found = await read_document(self._store, path, TagValidationReport)
        except ShardInvalid:  # damaged or edited, which another validation repairs
            found = None
        if found is None or not found[0].covers(tag_run, plan.shards):
            raise RunRefused(
                f"tag run {tag_run.run} still reads this run's text: {path} is missing, failed "
                f"or damaged, or does not cover every shard; run okp embeddings tag-validate "
                f"--run {tag_run.run} --shards all --name {command.validation} first"
            )
        checked = {
            check.shard: (check.status, check.tags_generation, check.rows)
            for check in found[0].checks
        }
        again = f"run okp embeddings tag-validate --run {tag_run.run} --shards all --name "
        again += f"{command.validation} again"
        lock = await tags.lock()
        for state in await tags.states(range(plan.shards), lock):
            done = state.tags
            seen = (state.status, done and done.tags.generation, done and done.rows)
            if checked.get(state.shard) != seen:
                raise RunRefused(
                    f"tag run {tag_run.run}'s shard {state.shard} is {state.status} and changed "
                    f"since {path}; {again}"
                )
            problems = receipt_problems(tag_run, state)
            if problems:
                raise RunRefused(
                    f"tag run {tag_run.run}'s receipts no longer pass the checks of {path}: "
                    f"{'; '.join(problems)}; {again}"
                )


__all__ = ["InputCleanup"]
