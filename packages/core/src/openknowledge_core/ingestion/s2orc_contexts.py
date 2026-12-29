"""Load the citing sentences a finished S2ORC v2 join recovered, as one whole release."""

from __future__ import annotations

import hashlib
from collections.abc import AsyncGenerator, Callable
from contextlib import aclosing
from datetime import datetime

from pydantic import BaseModel, ConfigDict, NonNegativeInt, PositiveInt, ValidationError

from openknowledge_contracts.datasets import ReleaseId
from openknowledge_contracts.manifests import ObjectName, ObjectPath, ObjectRef, Producer, Sha256Hex
from openknowledge_core.ingestion.commands import LoadS2orcContexts, LoadS2orcContextsResult
from openknowledge_core.ingestion.errors import (
    BaseRefused,
    ManifestInvalid,
    ObjectChanged,
    RowCountMismatch,
)
from openknowledge_core.ingestion.models import (
    AppliedRelease,
    ContextCounts,
    ContextReleases,
    held_release,
)
from openknowledge_core.ingestion.ports import (
    AppliedReleases,
    ArtifactStore,
    S2orcContexts,
    TableLoader,
)
from openknowledge_core.ingestion.service import DOCUMENT_LIMIT, read_small

TABLE = "s2orc_citation_contexts"
COHORT = "missing_s2_context"
GRAPH = "citations"


class _Document(BaseModel):
    model_config = ConfigDict(frozen=True, hide_input_in_errors=True)


class _Inputs(_Document):
    """The join's ``inputs.json``: ``end`` is the S2 release its cohorts were judged against."""

    text_release: ReleaseId
    end: ReleaseId
    buckets: tuple[NonNegativeInt, ...]


class _File(_Document):
    name: ObjectName
    generation: PositiveInt
    sha256: Sha256Hex


class _Stats(_Document):
    transitions: tuple[tuple[str, str, NonNegativeInt], ...]
    """Pairs by their cohort in the join's first and last graph release."""


class _Bucket(_Document):
    bucket: NonNegativeInt
    files: tuple[_File, ...]
    stats: _Stats


class _Success(_Document):
    """The join's ``success.json``, which it writes last."""

    prefix: str
    results: tuple[_Bucket, ...]


class S2orcContextsLoad:
    def __init__(
        self,
        *,
        store: ArtifactStore,
        tables: TableLoader,
        contexts: S2orcContexts,
        applied: AppliedReleases,
        producer: Producer,
        clock: Callable[[], datetime],
    ) -> None:
        self._store = store
        self._tables = tables
        self._contexts = contexts
        self._applied = applied
        self._producer = producer
        self._clock = clock

    async def load(self, command: LoadS2orcContexts) -> LoadS2orcContextsResult:
        """Fill an empty staging copy, check it against the join's own counts, then swap it in.

        The live table changes only in that swap, so a load that fails before it leaves the table
        as it was. A rerun starts over.
        """
        inputs = await self._document(command, "inputs.json", _Inputs)
        success = await self._document(command, "success.json", _Success)
        buckets = sorted(result.bucket for result in success.results)
        if success.prefix != command.prefix or buckets != sorted(inputs.buckets):
            raise ManifestInvalid(
                f"success.json under {command.prefix} does not list each bucket of that join once"
            )
        releases = ContextReleases(source=inputs.text_release, graph=inputs.end)
        await self._require_graph(releases)
        await self._refuse_older(releases)
        files = [(result, *_occurrences(command, result)) for result in success.results]
        # The files also hold the cohorts that stay out, so the copy takes less than their size.
        needed = sum([await self._size(ref) for _, ref, _ in files])
        uuid = await self._contexts.stage()
        # Another attempt may have swapped since the first check. One that stages from here on drops
        # this copy, so this load cannot replace what that one brings.
        await self._require_graph(releases)
        await self._refuse_older(releases)
        await self._contexts.require_free(needed)
        expected: dict[str, ContextCounts] = {}
        for result, ref, sha256 in files:
            mentions = await self._contexts.load(releases, ref.path, self._read(ref, sha256))
            pairs = sum(count for _, end, count in result.stats.transitions if end == COHORT)
            if pairs or mentions:
                expected[str(ref.path)] = ContextCounts(pairs, pairs, mentions)
        staged = await self._contexts.staged()
        wrong = sorted(
            name
            for name in expected.keys() | staged.keys()
            if expected.get(name) != staged.get(name)
        )
        if wrong or not expected:
            raise RowCountMismatch(
                f"{len(wrong)} of {len(success.results)} buckets do not hold the pairs the join "
                f"counted, each with one best mention and no index twice; {TABLE} is unchanged. "
                f"First: {wrong[0] if wrong else 'the join has no missing pairs'}"
            )
        total = sum(counts.mentions for counts in staged.values())
        if command.expect_mentions != total:
            raise RowCountMismatch(
                f"the join brought {total} mentions, not the expected {command.expect_mentions}; "
                f"{TABLE} is unchanged"
            )
        await self._applied.record(
            AppliedRelease(
                target=TABLE,
                target_uuid=uuid,
                release=releases.source,
                from_release=None,
                software_version=self._producer.software_version,
                image_digest=self._producer.image_digest,
                applied_at=self._clock(),
            )
        )
        await self._contexts.swap()
        return LoadS2orcContextsResult(
            source_release=releases.source,
            graph_release=releases.graph,
            pairs=sum(counts.pairs for counts in staged.values()),
            mentions=total,
        )

    async def _require_graph(self, releases: ContextReleases) -> None:
        table = await self._tables.table(GRAPH)
        graph = held_release(table, await self._applied.latest(table.name, table.uuid))
        if graph != releases.graph:
            raise BaseRefused(
                f"the join was judged against S2 {releases.graph}, but {GRAPH} holds "
                f"{graph or 'no known release'}"
            )

    async def _refuse_older(self, releases: ContextReleases) -> None:
        held = await self._contexts.held()
        if held is not None and held.source > releases.source:
            raise BaseRefused(
                f"{TABLE} holds S2ORC {held.source}, which is newer than {releases.source}"
            )

    async def _document[D: _Document](
        self, command: LoadS2orcContexts, name: str, kind: type[D]
    ) -> D:
        path = ObjectPath.under(command.bucket, command.prefix, name)
        stored = await self._store.stat(path)
        if stored is None:
            raise ManifestInvalid(f"{path} does not exist, so this is no finished join")
        data = await read_small(self._store, stored, DOCUMENT_LIMIT)
        if data is None:
            raise ManifestInvalid(f"{path} is over {DOCUMENT_LIMIT} bytes")
        try:
            return kind.model_validate_json(data)
        except ValidationError as exc:
            fields = ", ".join(
                ".".join(map(str, error["loc"]))
                for error in exc.errors(include_input=False, include_url=False)[:3]
            )
            raise ManifestInvalid(f"{path} is not what the join writes: {fields}") from None

    async def _size(self, ref: ObjectRef) -> int:
        stored = await self._store.stat(ref.path)
        if stored is None or stored.ref != ref:
            raise ObjectChanged(f"{ref.path} is no longer the file the join's success.json lists")
        return stored.size

    async def _read(self, ref: ObjectRef, sha256: Sha256Hex) -> AsyncGenerator[bytes, None]:
        digest = hashlib.sha256()
        source = await self._store.open_read(ref)
        async with aclosing(source.chunks) as chunks:
            async for chunk in chunks:
                digest.update(chunk)
                yield chunk
        if digest.hexdigest() != sha256:
            raise ObjectChanged(f"{ref.path}: read bytes disagree with the join's success.json")


def _occurrences(command: LoadS2orcContexts, result: _Bucket) -> tuple[ObjectRef, Sha256Hex]:
    folder = f"{ObjectPath.under(command.bucket, command.prefix, 'data', str(result.bucket)).name}/"
    found = [
        file
        for file in result.files
        if file.name.startswith(folder) and file.name.endswith("/occurrences.parquet")
    ]
    if len(found) != 1:
        raise ManifestInvalid(f"success.json lists {len(found)} occurrence files under {folder}")
    path = ObjectPath(bucket=command.bucket, name=found[0].name)
    return ObjectRef(path=path, generation=found[0].generation), found[0].sha256
