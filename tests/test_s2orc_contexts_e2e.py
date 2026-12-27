"""okp s2 load-s2orc-contexts against ClickHouse and fake GCS in Docker, which CI must have."""

from __future__ import annotations

import asyncio
import hashlib
import io
import json
from collections import Counter
from datetime import date
from typing import Any
from uuid import UUID

import httpx
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from click.testing import CliRunner

from openknowledge_adapters import gcs
from openknowledge_adapters.clickhouse.client import ClickHouseClient
from openknowledge_adapters.clickhouse.s2orc_contexts import ClickHouseS2orcContexts
from openknowledge_adapters.clickhouse.tables import ClickHouseAppliedReleases
from openknowledge_contracts.manifests import ObjectPath
from openknowledge_core.ingestion.errors import TableRejected
from openknowledge_core.ingestion.models import AppliedRelease, ContextReleases
from openknowledge_pipelines import cli
from tests import test_load_e2e as load_e2e
from tests.test_embedding_locations_e2e import env, on_gcs
from tests.test_load_e2e import query

# The same compose stack, started once more for this module, and the same skip without Docker.
ports = load_e2e.ports
pytestmark = load_e2e.pytestmark

CURATED = "openknowledge-508216-curated"
DECEMBER = ("2026-12-15", "2026-12-08")
JANUARY = ("2027-01-12", "2027-01-05")
MISSING, EXISTING, CANDIDATE = "missing_s2_context", "existing_s2_context", "s2orc_only_candidate"
LIVE = (
    "SELECT citing_corpusid, cited_corpusid, occurrence_index, marked_sentence, marker_grade, "
    "is_best, license_tier, source_release, graph_release FROM s2orc_citation_contexts "
    "ORDER BY ALL FORMAT TSV"
)


def mention(
    citing: int, cited: int, cohort: str, index: int = 0, **changed: object
) -> dict[str, Any]:
    return {
        "citing_corpusid": citing,
        "cited_corpusid": cited,
        "occurrence_index": index,
        "marked_sentence": f"{citing} cites <TARGET_CITE>[{cited}]</TARGET_CITE>, {index}.",
        "marker_grade": "single",
        "is_best_occurrence": index == 0,
        "license_tier": "cc_by",
        "license_raw": "CCBY",
        "canonical_occurrence": True,
        "cohort": cohort,
        **changed,
    }


ROWS = [
    mention(256, 10, MISSING),
    mention(256, 10, MISSING, 1, marker_grade="separable_multiple"),
    mention(256, 10, MISSING, 2**32, canonical_occurrence=False),
    mention(256, 11, EXISTING),
    mention(256, 12, CANDIDATE),
    mention(257, 2**32, MISSING, license_tier="none_or_publisher_oa", license_raw="NONE"),
]


def join(
    ports: dict[str, str],
    prefix: str,
    releases: tuple[str, str],
    rows: list[dict[str, Any]],
    *,
    sha256: str | None = None,
    generation: int | None = None,
    **inputs: str,
) -> None:
    """Write what a finished join of ``rows`` leaves, in two buckets, with these values wrong."""
    source, graph = releases

    async def work(store: gcs.GcsArtifactStore) -> None:
        async def put(name: str, data: bytes) -> dict[str, Any]:
            path = ObjectPath.under(CURATED, prefix, name)
            stored = await store.create(path, data, content_type="application/octet-stream")
            assert stored is not None
            digest = sha256 or hashlib.sha256(data).hexdigest()
            kept = stored.ref.generation if generation is None else generation
            return {"name": path.name, "generation": kept, "sha256": digest}

        results: list[dict[str, Any]] = []
        for bucket in (0, 1):
            mine = [row for row in rows if row["citing_corpusid"] % 256 == bucket]
            cohorts = {(r["citing_corpusid"], r["cited_corpusid"]): r["cohort"] for r in mine}
            table = pa.Table.from_pylist(
                [{**row, "release": date.fromisoformat(source)} for row in mine]
            )
            names = [
                f"cohort_{graph.replace('-', '_')}" if name == "cohort" else name
                for name in table.column_names
            ]
            file = io.BytesIO()
            pq.write_table(table.rename_columns(names), file)  # pyright: ignore[reportUnknownMemberType]
            results.append(
                {
                    "bucket": bucket,
                    "files": [
                        await put(f"data/{bucket}/a/occurrences.parquet", file.getvalue()),
                        await put(f"data/{bucket}/a/pairs.parquet", b"unused"),
                    ],
                    "stats": {
                        "transitions": [
                            [EXISTING, cohort, pairs]
                            for cohort, pairs in Counter(cohorts.values()).items()
                        ]
                    },
                }
            )
        pinned = {"text_release": source, "end": graph, "buckets": [0, 1], **inputs}
        await put("inputs.json", json.dumps(pinned).encode())
        await put("success.json", json.dumps({"prefix": prefix, "results": results}).encode())

    on_gcs(ports, work)


def graph_is(ports: dict[str, str], release: str) -> None:
    """Record that the live citations hold this S2 release."""
    query(
        ports,
        "INSERT INTO applied (target, target_uuid, release, software_version, applied_at) "
        f"SELECT name, uuid, '{release}', 'test', now64(3) FROM system.tables "
        "WHERE database = currentDatabase() AND name = 'citations'",
    )


def load(ports: dict[str, str], prefix: str, mentions: int) -> tuple[int, str]:
    command = ["s2", "load-s2orc-contexts", "--bucket", CURATED, "--prefix", prefix]
    command += ["--expect-mentions", str(mentions)]
    result = CliRunner().invoke(cli.main, command, env=env(ports))
    return result.exit_code, result.output


@pytest.fixture(scope="module", autouse=True)
def december(ports: dict[str, str]) -> str:
    """The first load, whose rows every test starts from."""
    httpx.post(
        f"http://127.0.0.1:{ports['GCS_PORT']}/storage/v1/b",
        params={"project": "e2e"},
        json={"name": CURATED},
    ).raise_for_status()
    query(ports, "INSERT INTO citations (citationid, citingcorpusid) VALUES (1, 256)")
    graph_is(ports, DECEMBER[1])
    join(ports, "runs/december", DECEMBER, ROWS)
    code, output = load(ports, "runs/december", 3)
    assert code == 0, output
    assert json.loads(output.splitlines()[-1]) == {
        "source_release": DECEMBER[0],
        "graph_release": DECEMBER[1],
        "pairs": 2,
        "mentions": 3,
    }
    return query(ports, LIVE)


def test_only_canonical_mentions_of_the_missing_cohort_load_and_a_rerun_adds_none(
    ports: dict[str, str], december: str
) -> None:
    releases = "\t".join(DECEMBER)
    assert december.splitlines() == [
        "256\t10\t0\t256 cites <TARGET_CITE>[10]</TARGET_CITE>, 0.\tsingle\ttrue\t"
        f"cc_by\t{releases}",
        "256\t10\t1\t256 cites <TARGET_CITE>[10]</TARGET_CITE>, 1.\tseparable_multiple\tfalse\t"
        f"cc_by\t{releases}",
        "257\t4294967296\t0\t257 cites <TARGET_CITE>[4294967296]</TARGET_CITE>, 0.\tsingle\ttrue\t"
        f"none_or_publisher_oa\t{releases}",
    ]
    join(ports, "", DECEMBER, ROWS)
    code, output = load(ports, "", 3)
    assert code == 0, output
    assert query(ports, LIVE) == december

    code, output = load(ports, "runs/december", 4)
    assert code == 1
    assert "brought 3 mentions, not the expected 4" in output
    assert query(ports, LIVE) == december

    missing = CliRunner().invoke(
        cli.main,
        ["s2", "load-s2orc-contexts", "--bucket", CURATED, "--prefix", "runs/december"],
        env=env(ports),
    )
    assert missing.exit_code == 2
    assert "--expect-mentions" in missing.output
    assert query(ports, LIVE) == december


NEW = mention(257, 1, MISSING)
SECOND = mention(257, 1, MISSING, 1)


@pytest.mark.parametrize(
    ("name", "rows", "wrong", "message"),
    [
        ("tier", [NEW | {"license_tier": "new"}], {}, "failed with code"),
        ("number", [NEW | {"license_tier": "1"}], {}, "a grade or tier is not a name"),
        ("grade_number", [NEW | {"marker_grade": "1"}], {}, "a grade or tier is not a name"),
        ("negative", [NEW | {"cited_corpusid": -1}], {}, "an ID or index is out of range"),
        ("wrapped", [NEW | {"occurrence_index": 2**32 + 1}], {}, "an ID or index is out of range"),
        ("sentence", [NEW | {"marked_sentence": ""}], {}, "a sentence is empty"),
        ("twice", [NEW, NEW], {}, "1 of 2 buckets do not hold the pairs"),
        ("index", [NEW, SECOND, SECOND], {}, "1 of 2 buckets do not hold the pairs"),
        ("best", [NEW, SECOND | {"is_best_occurrence": True}], {}, "1 of 2 buckets do not hold"),
        ("generation", [NEW], {"generation": 0}, "results.0.files.0.generation"),
        ("bytes", [NEW], {"sha256": "0" * 64}, "read bytes disagree"),
        ("graph", [NEW], {"end": "2027-01-06"}, "but citations holds 2027-01-05"),
        ("source", [NEW], {"text_release": "2027-01-13"}, "another S2ORC release"),
    ],
)
def test_a_failed_load_leaves_the_live_table_as_it_was(
    ports: dict[str, str],
    december: str,
    name: str,
    rows: list[dict[str, Any]],
    wrong: dict[str, Any],
    message: str,
) -> None:
    graph_is(ports, JANUARY[1])
    join(ports, f"runs/{name}", JANUARY, [mention(256, 1, MISSING), *rows], **wrong)
    code, output = load(ports, f"runs/{name}", 1 + len(rows))
    assert code == 1
    assert message in output
    assert query(ports, LIVE) == december


def test_an_attempt_that_lost_its_copy_to_another_cannot_swap(
    ports: dict[str, str], december: str
) -> None:
    async def attempts() -> None:
        async with httpx.AsyncClient(
            base_url=f"http://127.0.0.1:{ports['CLICKHOUSE_PORT']}",
            headers={"X-ClickHouse-User": "openknowledge", "X-ClickHouse-Key": "openknowledge"},
        ) as http:
            client = ClickHouseClient(http, database="openknowledge")
            first, second = ClickHouseS2orcContexts(client), ClickHouseS2orcContexts(client)
            await first.stage()
            await second.stage()
            with pytest.raises(TableRejected):
                await first.swap()

            # Both look for others' copies at the same moment, so each must already have its own.
            looking = asyncio.Barrier(2)

            class Meeting(ClickHouseClient):
                async def rows(
                    self, query: str, *, query_id: str | None = None, **parameters: str
                ) -> list[dict[str, Any]]:
                    if "pattern" in parameters:
                        await looking.wait()
                    return await super().rows(query, query_id=query_id, **parameters)

            meeting = Meeting(http, database="openknowledge")
            pair = [ClickHouseS2orcContexts(meeting), ClickHouseS2orcContexts(meeting)]
            await asyncio.gather(*(attempt.stage() for attempt in pair))
            for attempt in pair:
                with pytest.raises(TableRejected):
                    await attempt.swap()

    asyncio.run(attempts())
    assert query(ports, LIVE) == december


def test_a_newer_release_replaces_every_row_and_an_older_one_is_refused(
    ports: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    graph_is(ports, JANUARY[1])
    join(ports, "runs/january", JANUARY, [mention(256, 10, EXISTING), mention(257, 99, MISSING)])
    code, output = load(ports, "runs/january", 1)
    assert code == 0, output
    now = query(ports, LIVE)
    assert [row.split("\t")[:2] for row in now.splitlines()] == [["257", "99"]]
    # The live table is the one the load recorded, and no attempt's copy is left.
    tables = "FROM system.tables WHERE startsWith(name, 's2orc_citation_contexts')"
    assert query(ports, f"SELECT name {tables}") == "s2orc_citation_contexts\n"
    recorded = f"SELECT release FROM applied WHERE target_uuid IN (SELECT uuid {tables})"
    assert query(ports, recorded) == f"{JANUARY[0]}\n"

    join(ports, "runs/older", (DECEMBER[0], JANUARY[1]), ROWS)
    code, output = load(ports, "runs/older", 3)
    assert code == 1
    assert "which is newer than 2026-12-15" in output
    assert query(ports, LIVE) == now

    # The newer release went live only after the older load had checked for one.
    held, checks = ClickHouseS2orcContexts.held, iter([True])

    async def late(self: ClickHouseS2orcContexts) -> ContextReleases | None:
        return None if next(checks, False) else await held(self)

    monkeypatch.setattr(ClickHouseS2orcContexts, "held", late)
    code, output = load(ports, "runs/older", 3)
    assert code == 1
    assert "which is newer than 2026-12-15" in output
    assert query(ports, LIVE) == now

    # Citations moved to a newer release after the initial check and before staging finished.
    latest, graph_checks = ClickHouseAppliedReleases.latest, iter([True])

    async def graph_moved(
        self: ClickHouseAppliedReleases, target: str, target_uuid: UUID
    ) -> AppliedRelease | None:
        found = await latest(self, target, target_uuid)
        if target == "citations" and not next(graph_checks, False):
            return None
        return found

    monkeypatch.setattr(ClickHouseAppliedReleases, "latest", graph_moved)
    code, output = load(ports, "runs/january", 1)
    assert code == 1
    assert "but citations holds no known release" in output
    assert query(ports, LIVE) == now
