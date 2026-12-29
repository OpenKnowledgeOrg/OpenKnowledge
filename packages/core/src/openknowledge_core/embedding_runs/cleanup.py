"""Deleting an embedding run's exported text, once nothing needs it any more.

It reads both the embedding run's documents and those of every tag run that reads its text,
so it lives apart from either.
"""

from __future__ import annotations

import json
from typing import cast

from openknowledge_contracts.manifests import ObjectPath
from openknowledge_core.embedding_runs.commands import CleanupInputs, CleanupResult, TagCommand
from openknowledge_core.embedding_runs.errors import RunRefused
from openknowledge_core.embedding_runs.models import TAG_RUNS, ShardPlan, TagRunConfig
from openknowledge_core.embedding_runs.ports import RunStore
from openknowledge_core.embedding_runs.service import (
    DOCUMENT_LIMIT,
    RunDocuments,
    ShardState,
    bounded,
    require_validated,
)
from openknowledge_core.embedding_runs.tagging import TagDocuments, receipt_problems
from openknowledge_core.ingestion.service import read_small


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
        report = await self._report(path)
        if not _covers(report, tag_run.sha256, plan.shards):
            raise RunRefused(
                f"tag run {tag_run.run} still reads this run's text: {path} is missing, "
                f"failed or does not cover every shard; run okp embeddings tag-validate "
                f"--run {tag_run.run} --shards all --name {command.validation} first"
            )
        checked = _recorded(report)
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

    async def _report(self, path: ObjectPath) -> dict[str, object]:
        stored = await self._store.stat(path)
        data = None if stored is None else await read_small(self._store, stored, DOCUMENT_LIMIT)
        return cast(dict[str, object], json.loads(data)) if data else {}


def _covers(report: dict[str, object], config_sha256: str, shards: int) -> bool:
    """Whether a validation report passed, for that config, on every shard of the plan."""
    return (
        report.get("passed") is True
        and report.get("config_sha256") == config_sha256
        and sorted(cast(list[int], report.get("shards", []))) == list(range(shards))
    )


def _recorded(report: dict[str, object]) -> dict[int, tuple[object, object, object]]:
    """Each shard's status, tags generation and rows in a tag validation report."""
    return {
        cast(int, check["shard"]): (
            check.get("status"),
            check.get("tags_generation"),
            check.get("rows"),
        )
        for check in cast(list[dict[str, object]], report.get("checks", []))
    }


__all__ = ["InputCleanup"]
