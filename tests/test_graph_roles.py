"""Least-privilege rehearsal: each graph component runs under its own PostgreSQL role."""

from collections.abc import AsyncIterator
from pathlib import Path
from typing import Literal

import pytest
from sqlalchemy import text
from sqlalchemy.exc import DBAPIError, IntegrityError
from sqlalchemy.ext.asyncio import AsyncEngine

from services.graph.dispatch import CreateTask, GraphQueue, Receipt, sweep_once
from services.graph.main import Attempt
from services.graph.main_path import main_path
from services.graph.postgres import PostgresRepository
from tests.test_graph_postgres import QUEUE, SCHEMA, connect, new_job, run_script

RUNTIME = ("graph_app", "graph_worker", "graph_dispatch")
GRANTS = (Path(__file__).parents[1] / "services/graph/grants.sql").read_text()

DENIED = [
    ("graph_app", "UPDATE graph.jobs SET input_json = '{}'"),
    ("graph_app", "UPDATE graph.jobs SET result_json = '{}'"),
    ("graph_app", "UPDATE graph.jobs SET dispatch_generation = 9"),
    (
        "graph_app",
        "INSERT INTO graph.jobs (job_id, dispatch_acked) VALUES (gen_random_uuid(), true)",
    ),
    ("graph_worker", "SELECT owner_id FROM graph.jobs"),
    ("graph_worker", "UPDATE graph.jobs SET input_json = '{}'"),
    ("graph_worker", "UPDATE graph.jobs SET reservation_id = NULL"),
    ("graph_worker", "INSERT INTO graph.jobs (job_id) VALUES (gen_random_uuid())"),
    ("graph_worker", "UPDATE graph.jobs SET destination = NULL"),
    ("graph_app", "UPDATE graph.jobs SET destination = NULL"),
    (
        "graph_app",
        "INSERT INTO graph.jobs (job_id, destination) VALUES (gen_random_uuid(), 'x')",
    ),
    ("graph_dispatch", "SELECT input_json FROM graph.jobs"),
    ("graph_dispatch", "SELECT result_json FROM graph.jobs"),
    ("graph_dispatch", "SELECT owner_id FROM graph.jobs"),
    ("graph_dispatch", "UPDATE graph.jobs SET result_json = '{}'"),
    ("graph_dispatch", "UPDATE graph.jobs SET attempts = 0"),
    *(
        (role, sql)
        for role in RUNTIME
        for sql in (
            "SELECT * FROM graph.jobs",
            "DELETE FROM graph.jobs",
            "TRUNCATE graph.jobs",
            "CREATE TABLE graph.shadow (id int)",
            "SET ROLE graph_owner",
        )
    ),
]


@pytest.fixture
async def roles() -> AsyncIterator[dict[str, AsyncEngine]]:
    admin = connect()
    engines = {role: connect(f"{role}_login") for role in RUNTIME}
    try:
        async with admin.begin() as conn:
            await conn.execute(text("CREATE ROLE graph_owner NOLOGIN"))
            for role in RUNTIME:
                await conn.execute(text(f"CREATE ROLE {role} NOLOGIN"))
                await conn.execute(text(f"CREATE ROLE {role}_login LOGIN IN ROLE {role}"))
            await conn.execute(text("CREATE SCHEMA graph AUTHORIZATION graph_owner"))
            await conn.execute(text("SET LOCAL ROLE graph_owner"))
            await run_script(conn, SCHEMA + GRANTS)
        try:
            yield engines | {"admin": admin}
        finally:
            for db in engines.values():
                await db.dispose()
            async with admin.begin() as conn:
                await conn.execute(text(f"DROP OWNED BY graph_owner, {', '.join(RUNTIME)}"))
                for role in RUNTIME:
                    await conn.execute(text(f"DROP ROLE {role}_login"))
                await conn.execute(text(f"DROP ROLE graph_owner, {', '.join(RUNTIME)}"))
    finally:
        await admin.dispose()


async def test_each_role_runs_its_job_operations(roles: dict[str, AsyncEngine]) -> None:
    app, worker, dispatch = (PostgresRepository(roles[role]) for role in RUNTIME)
    done, cancelled, lost = (new_job() for _ in range(3))
    sent: list[str] = []

    class Queue:
        async def create_task(self, request: CreateTask, *, seconds: float) -> Receipt:
            sent.append(request.name)
            return Receipt(name=request.name, outcome="created")

    class Lookup:
        async def presence(self, name: str, *, seconds: float) -> Literal["missing"]:
            return "missing"

    async def admin(sql: str) -> None:
        async with roles["admin"].begin() as conn:
            await conn.execute(text(sql))

    for job in (done, cancelled, lost):
        await app.insert(job)
    assert await sweep_once(dispatch, QUEUE, Queue()) == 3
    attempt = await worker.claim(done.job_id)
    assert isinstance(attempt, Attempt)
    assert await worker.publish(done.job_id, attempt.attempt_id, main_path(attempt.graph))
    assert isinstance(await worker.claim(cancelled.job_id), Attempt)
    assert await app.cancel(cancelled.job_id, cancelled.owner_id)
    assert await worker.claim(cancelled.job_id) == "terminal"
    assert isinstance(await worker.claim(lost.job_id), Attempt)
    assert await worker.claim(lost.job_id) == "busy"
    await admin("UPDATE graph.jobs SET lease_until = now() WHERE state = 'running'")
    assert await sweep_once(dispatch, QUEUE, Queue()) == 1
    await admin("UPDATE graph.jobs SET dispatch_due = now() WHERE state = 'queued'")
    assert await sweep_once(dispatch, QUEUE, Queue(), lookup=Lookup()) == 0
    assert await sweep_once(dispatch, QUEUE, Queue()) == 1
    assert [name.rsplit("/", 1)[1] for name in sent[3:]] == [
        f"graph-{lost.job_id.hex}-2",
        f"graph-{lost.job_id.hex}-3",
    ]
    await admin("UPDATE graph.jobs SET dispatch_due = now() WHERE state = 'queued'")
    assert await sweep_once(dispatch, QUEUE, Queue(), lookup=Lookup()) == 0
    assert await dispatch.reserve_dispatch(QUEUE.destination) is None
    async with roles["admin"].connect() as conn:
        rows = await conn.execute(text("SELECT state, count(*) FROM graph.jobs GROUP BY state"))
        assert {state: count for state, count in rows} == {
            "succeeded": 1,
            "cancelled": 1,
            "failed": 1,
        }


async def test_restricted_columns_and_schema_access(roles: dict[str, AsyncEngine]) -> None:
    await PostgresRepository(roles["graph_app"]).insert(new_job())
    allowed: list[tuple[str, str]] = []
    for role, sql in DENIED:
        try:
            async with roles[role].begin() as conn:
                await conn.execute(text(sql))
        except DBAPIError as error:
            assert "permission denied" in str(error.orig), (role, sql)
        else:
            allowed.append((role, sql))
    assert allowed == []


async def test_runtime_updates_cannot_bypass_claims_or_rewrite_results(
    roles: dict[str, AsyncEngine],
) -> None:
    app = PostgresRepository(roles["graph_app"])
    worker = PostgresRepository(roles["graph_worker"])
    job = new_job()
    await app.insert(job)

    async def rejected(role: str, changes: str) -> None:
        with pytest.raises(IntegrityError, match="immutable"):
            async with roles[role].begin() as conn:
                await conn.execute(text(f"UPDATE graph.jobs SET {changes}"))

    await rejected("graph_app", "state='running', attempt_id=gen_random_uuid(), lease_until=now()")
    await rejected("graph_worker", "state='succeeded', result_json='{}'")
    attempt = await worker.claim(job.job_id)
    assert isinstance(attempt, Attempt)
    await rejected("graph_worker", "attempt_id=gen_random_uuid(), attempts=attempts+1")
    for role, state in (
        ("graph_worker", "cancelled"),
        ("graph_dispatch", "cancelled"),
        ("graph_app", "failed"),
        ("graph_dispatch", "failed"),
        ("graph_worker", "expired"),
        ("graph_dispatch", "expired"),
    ):
        await rejected(role, f"state='{state}', attempt_id=NULL, lease_until=NULL")
    await rejected("graph_dispatch", "lease_until=now()")
    await rejected("graph_worker", "attempts=0")
    await rejected("graph_worker", "lease_until=now()+interval '1 day'")
    assert await worker.publish(job.job_id, attempt.attempt_id, main_path(job.graph))
    await rejected("graph_worker", "result_json='{}'")
    await rejected("graph_dispatch", "dispatch_acked=false")


async def test_destination_is_bound_before_the_first_send(roles: dict[str, AsyncEngine]) -> None:
    app, worker, dispatch = (PostgresRepository(roles[role]) for role in RUNTIME)
    moved = GraphQueue(project_id="graph-moved", project_number="987654321", region="us-east1")
    ambiguous, lapsed, acked, fresh = (new_job() for _ in range(4))
    sent: list[str] = []
    probed: list[str] = []

    class Queue:
        def __init__(self, fail: bool = False) -> None:
            self.fail = fail

        async def create_task(self, request: CreateTask, *, seconds: float) -> Receipt:
            sent.append(request.name)
            if self.fail:
                raise ConnectionError("outcome unknown")
            return Receipt(name=request.name, outcome="created")

    class Lookup:
        async def presence(self, name: str, *, seconds: float) -> Literal["missing"]:
            probed.append(name)
            return "missing"

    async def admin(sql: str) -> None:
        async with roles["admin"].begin() as conn:
            await conn.execute(text(sql))

    await app.insert(ambiguous)
    with pytest.raises(ConnectionError):
        await sweep_once(dispatch, QUEUE, Queue(fail=True))
    for job in (lapsed, acked):
        await app.insert(job)
    assert await sweep_once(dispatch, QUEUE, Queue()) == 2
    assert isinstance(await worker.claim(lapsed.job_id), Attempt)
    await admin("UPDATE graph.jobs SET lease_until = now() WHERE state = 'running'")
    await admin("UPDATE graph.jobs SET dispatch_due = now()")
    # The project number alone selects the Cloud Run target behind the same task names.
    renumbered = QUEUE.model_copy(update={"project_number": "111111111"})
    del sent[:]
    assert await sweep_once(dispatch, renumbered, Queue(), lookup=Lookup()) == 0
    assert sent == probed == []
    await app.insert(fresh)

    # The old jobs are due first, yet the moved queue neither sends nor probes them.
    assert await sweep_once(dispatch, moved, Queue(), lookup=Lookup()) == 1
    assert sent == [
        f"projects/graph-moved/locations/us-east1/queues/ok-graph/tasks/graph-{fresh.job_id.hex}-1"
    ]
    assert probed == []
    assert await dispatch.reserve_dispatch(moved.destination) is None
    with pytest.raises(IntegrityError, match="immutable"):
        async with roles["graph_dispatch"].begin() as conn:
            await conn.execute(text(f"UPDATE graph.jobs SET destination = '{moved.destination}'"))

    # The bound queue still finishes them under their original names.
    await admin("UPDATE graph.jobs SET dispatch_due = now()")
    del sent[:]
    assert await sweep_once(dispatch, QUEUE, Queue(), lookup=Lookup()) == 2
    old = "projects/graph-test/locations/europe-west4/queues/ok-graph/tasks"
    assert sorted(sent) == sorted(
        [f"{old}/graph-{ambiguous.job_id.hex}-1", f"{old}/graph-{lapsed.job_id.hex}-2"]
    )
    assert probed == [f"{old}/graph-{acked.job_id.hex}-1"]
