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
)
from openknowledge_core.embedding_runs.tagging import TagDocuments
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
        path = command.paths.report(f"validation-{command.validation}.json")
        report = await self._report(path)
        if not _covers(report, command.config.sha256, plan.shards):
            raise RunRefused(
                f"{path} is missing, failed or does not cover every shard; run "
                f"okp embeddings validate --shards all --name {command.validation} first"
            )
        lock = await documents.lock()
        image = None if lock is None else lock.image_digest
        checked = _generations(report, "vectors_generation")
        states = await documents.states(range(plan.shards), image)
        for state in states:
            generation = None if state.vectors is None else state.vectors.vectors.generation
            if state.status not in ("done", "empty") or checked.get(state.shard) != generation:
                raise RunRefused(f"shard {state.shard} changed since {path}; validate again")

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
        """Refuse unless the tag run's full validation passed and its shards are unchanged."""
        tags = TagDocuments(self._store, TagCommand(bucket=command.bucket, run=tag_run.run))
        path = tags.paths.report(f"validation-{command.validation}.json")
        report = await self._report(path)
        if not _covers(report, tag_run.sha256, plan.shards):
            raise RunRefused(
                f"tag run {tag_run.run} still reads this run's text: {path} is missing, "
                f"failed or does not cover every shard; run okp embeddings tag-validate "
                f"--run {tag_run.run} --shards all --name {command.validation} first"
            )
        checked = _generations(report, "tags_generation")
        lock = await tags.lock()
        for state in await tags.states(range(plan.shards), lock):
            generation = None if state.tags is None else state.tags.tags.generation
            if state.status not in ("done", "empty") or checked.get(state.shard) != generation:
                raise RunRefused(
                    f"tag run {tag_run.run}'s shard {state.shard} is {state.status} and changed "
                    f"since {path}; run okp embeddings tag-validate --run {tag_run.run} "
                    f"--shards all --name {command.validation} again"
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


def _generations(report: dict[str, object], key: str) -> dict[int, object]:
    """Each shard's object generation as a validation report recorded it; None if empty."""
    return {
        cast(int, check["shard"]): check.get(key)
        for check in cast(list[dict[str, object]], report.get("checks", []))
    }


__all__ = ["InputCleanup"]
