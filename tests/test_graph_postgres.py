"""OK_GRAPH_TEST_SOCKET must point to disposable PostgreSQL (graph_test/ok_graph_test)."""

import asyncio
import os
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import uuid4

import pytest
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine

from services.graph import dispatch as sender
from services.graph.dispatch import CreateTask, GraphQueue, Receipt, sweep_once
from services.graph.main import Attempt, Repository, Task
from services.graph.main_path import MainPath, main_path
from services.graph.postgres import Job, PostgresRepository
from tests.test_graph import graph

QUEUE = GraphQueue(project_id="graph-test", project_number="123456789", region="europe-west4")
SCHEMA = (Path(__file__).parents[1] / "services/graph/jobs.sql").read_text()


@pytest.fixture
async def engine() -> AsyncIterator[AsyncEngine]:
    directory = os.environ.get("OK_GRAPH_TEST_SOCKET")
    if not directory:
        if os.environ.get("GITHUB_ACTIONS"):
            pytest.fail("CI requires OK_GRAPH_TEST_SOCKET")
        pytest.skip("requires an isolated PostgreSQL Unix socket")
    assert Path(directory).is_absolute() and (Path(directory) / ".s.PGSQL.5432").is_socket()
    db = create_async_engine(
        "postgresql+asyncpg://graph_test@/ok_graph_test",
        connect_args=dict(
            host=directory, port=5432, ssl=False, password=lambda: "", timeout=5, command_timeout=5
        ),
        hide_parameters=True,
    )
    try:
        async with db.begin() as conn:
            await conn.execute(text("CREATE SCHEMA graph"))
            # asyncpg accepts multi-statement DDL outside prepared statements.
            raw = await conn.get_raw_connection()
            assert raw.driver_connection is not None
            await raw.driver_connection.execute(SCHEMA)
        try:
            yield db
        finally:
            async with db.begin() as conn:
                await conn.execute(text("DROP TABLE graph.jobs"))
                await conn.execute(text("DROP FUNCTION graph.reject_input_update()"))
                await conn.execute(text("DROP SCHEMA graph"))
    finally:
        await db.dispose()


def new_job() -> Job:
    return Job(
        job_id=uuid4(),
        owner_id=uuid4(),
        expires_at=datetime.now(UTC) + timedelta(hours=1),
        graph=graph((1, 2), (2, 3)),
    )


async def test_single_claim_and_durable_publication(engine: AsyncEngine) -> None:
    job = new_job()
    jobs = PostgresRepository(engine)
    worker: Repository = jobs
    assert await worker.claim(job.job_id) == "unknown"
    await jobs.insert(job)
    with pytest.raises(IntegrityError):
        await jobs.insert(job.model_copy(update={"graph": graph()}))

    claims = await asyncio.gather(worker.claim(job.job_id), worker.claim(job.job_id))
    assert claims.count("busy") == 1
    (attempt,) = (claim for claim in claims if isinstance(claim, Attempt))
    assert attempt.graph == job.graph and attempt.input_sha256 == job.graph.fingerprint()
    result = main_path(attempt.graph)
    assert await worker.publish(job.job_id, attempt.attempt_id, result)
    await engine.dispose()
    assert not await jobs.cancel(job.job_id, job.owner_id)
    assert not await worker.publish(job.job_id, attempt.attempt_id, main_path(graph()))
    assert await worker.claim(job.job_id) == "terminal"
    async with engine.connect() as conn:
        data = await conn.scalar(text("SELECT result_json FROM graph.jobs WHERE state='succeeded'"))
        assert MainPath.model_validate_json(data) == result


async def test_reclaim_and_exhaustion(engine: AsyncEngine) -> None:
    job = new_job()
    jobs = PostgresRepository(engine)
    await jobs.insert(job)
    result = main_path(job.graph)
    previous = uuid4()
    for _ in range(3):
        attempt = await jobs.claim(job.job_id)
        assert isinstance(attempt, Attempt) and attempt.attempt_id != previous
        assert not await jobs.publish(job.job_id, previous, result)
        assert await jobs.claim(job.job_id) == "busy"
        async with engine.begin() as conn:
            await conn.execute(text("UPDATE graph.jobs SET lease_until = clock_timestamp()"))
        previous = attempt.attempt_id
        assert not await jobs.publish(job.job_id, previous, result)
    assert await jobs.claim(job.job_id) == "terminal"
    async with engine.connect() as conn:
        row = await conn.execute(text("SELECT state, attempts, result_json FROM graph.jobs"))
        assert row.one() == ("failed", 3, None)


async def test_expired_inputs_cannot_be_extended(engine: AsyncEngine) -> None:
    job = new_job().model_copy(update={"expires_at": datetime.now(UTC) - timedelta(minutes=1)})
    jobs = PostgresRepository(engine)
    await jobs.insert(job)
    with pytest.raises(IntegrityError, match="immutable"):
        async with engine.begin() as conn:
            await conn.execute(text("UPDATE graph.jobs SET expires_at = now() + interval '1h'"))
    assert await jobs.reserve_dispatch() is None
    assert await jobs.reconcile() == 1
    assert await jobs.claim(job.job_id) == "terminal"
    async with engine.connect() as conn:
        assert await conn.scalar(text("SELECT state FROM graph.jobs")) == "expired"


async def test_fence_cancelled_job(engine: AsyncEngine) -> None:
    job = new_job()
    jobs = PostgresRepository(engine)
    await jobs.insert(job)
    attempt = await jobs.claim(job.job_id)
    assert isinstance(attempt, Attempt)
    assert not await jobs.cancel(job.job_id, uuid4())
    assert await jobs.cancel(job.job_id, job.owner_id)
    assert not await jobs.publish(job.job_id, attempt.attempt_id, main_path(job.graph))
    assert await jobs.claim(job.job_id) == "terminal"
    async with engine.connect() as conn:
        row = await conn.execute(text("SELECT state, result_json FROM graph.jobs"))
        assert row.one() == ("cancelled", None)


async def test_dispatch_retry_and_lost_delivery(engine: AsyncEngine) -> None:
    jobs = PostgresRepository(engine)
    job = new_job()
    await jobs.insert(job)
    await engine.dispose()
    reservations = await asyncio.gather(jobs.reserve_dispatch(), jobs.reserve_dispatch())
    (first,) = (r for r in reservations if r is not None)
    assert Task.model_validate_json(first.body).job_id == job.job_id

    # The sender crashed before recording the outcome. No new task name is safe yet.
    async with engine.begin() as conn:
        await conn.execute(text("UPDATE graph.jobs SET dispatch_due = clock_timestamp()"))
    assert await jobs.reconcile() == 0
    retry = await jobs.reserve_dispatch()
    assert retry and retry.task_name == first.task_name and retry.body == first.body
    assert not await jobs.acknowledge(first)
    assert await jobs.acknowledge(retry)
    assert await jobs.reserve_dispatch() is None
    assert await jobs.reconcile() == 0

    # A backlog alone must not duplicate tasks. Confirm loss for this generation.
    async with engine.begin() as conn:
        await conn.execute(text("UPDATE graph.jobs SET dispatch_due = clock_timestamp()"))
    assert await jobs.reconcile() == 0
    assert await jobs.reconcile(missing=retry) == 1
    replacement = await jobs.reserve_dispatch()
    assert replacement and replacement.task_name != first.task_name
    assert replacement.generation == first.generation + 1 and replacement.body == first.body
    assert not await jobs.acknowledge(retry)
    assert await jobs.acknowledge(replacement)
    async with engine.begin() as conn:
        await conn.execute(text("UPDATE graph.jobs SET dispatch_due = clock_timestamp()"))
    assert await jobs.reconcile(missing=retry) == 0
    assert await jobs.cancel(job.job_id, job.owner_id)
    assert not await jobs.acknowledge(replacement)
    assert await jobs.reconcile() == 0
    assert await jobs.reserve_dispatch() is None


async def test_sweep_recovers_worker_loss_without_delivery(engine: AsyncEngine) -> None:
    jobs = PostgresRepository(engine)
    job = new_job()
    await jobs.insert(job)
    for generation in (1, 2, 3):
        dispatch = await jobs.reserve_dispatch()
        assert dispatch and dispatch.generation == generation
        attempt = await jobs.claim(job.job_id)
        assert isinstance(attempt, Attempt)
        assert not await jobs.acknowledge(dispatch)
        assert await jobs.reconcile() == 0
        async with engine.begin() as conn:
            await conn.execute(text("UPDATE graph.jobs SET lease_until = clock_timestamp()"))
        assert sum(await asyncio.gather(jobs.reconcile(), jobs.reconcile())) == 1
        assert not await jobs.publish(job.job_id, attempt.attempt_id, main_path(job.graph))
    assert await jobs.reserve_dispatch() is None
    async with engine.connect() as conn:
        row = await conn.execute(
            text("SELECT state, attempts, dispatch_generation FROM graph.jobs")
        )
        assert row.one() == ("failed", 3, 3)


async def test_uncertain_enqueue_reuses_exact_task(
    engine: AsyncEngine, monkeypatch: pytest.MonkeyPatch
) -> None:
    jobs = PostgresRepository(engine)
    job = new_job()
    await jobs.insert(job)
    requests: list[CreateTask] = []
    monkeypatch.setattr(sender, "CREATE_TIMEOUT", 0.05)

    class Queue:
        async def create_task(self, request: CreateTask, *, seconds: float) -> Receipt:
            assert seconds == 0.05
            requests.append(request)
            if len(requests) == 1:
                await asyncio.Event().wait()  # Created, but the response never arrived.
            name = "another-task" if len(requests) == 2 else request.name
            return Receipt(name=name, outcome="already_exists")

    client = Queue()
    with pytest.raises(TimeoutError):
        await sweep_once(jobs, QUEUE, client)
    assert await sweep_once(jobs, QUEUE, client) == 0
    parent = "projects/graph-test/locations/europe-west4/queues/ok-graph"
    assert requests[0].model_dump() == {
        "parent": parent,
        "name": f"{parent}/tasks/graph-{job.job_id.hex}-1",
        "url": "https://ok-graph-123456789.europe-west4.run.app/v1/tasks/graph",
        "http_method": "POST",
        "content_type": "application/json",
        "body": f'{{"job_id":"{job.job_id}"}}'.encode(),
        "dispatch_deadline_seconds": 1500,
    }
    async with engine.begin() as conn:
        await conn.execute(text("UPDATE graph.jobs SET dispatch_due = clock_timestamp()"))
    with pytest.raises(ValueError, match="receipt"):
        await sweep_once(jobs, QUEUE, client)
    async with engine.begin() as conn:
        await conn.execute(text("UPDATE graph.jobs SET dispatch_due = clock_timestamp()"))
    assert await sweep_once(jobs, QUEUE, client) == 1
    assert requests == [requests[0]] * 3
    async with engine.connect() as conn:
        row = await conn.execute(text("SELECT dispatch_acked, attempts FROM graph.jobs"))
        assert row.one() == (True, 0)


async def test_sweep_bounds_and_cancel_during_send(engine: AsyncEngine) -> None:
    jobs = PostgresRepository(engine)
    batch = [new_job() for _ in range(11)]
    for job in batch:
        await jobs.insert(job)
    assert isinstance(await jobs.claim(batch[0].job_id), Attempt)
    async with engine.begin() as conn:
        await conn.execute(text("UPDATE graph.jobs SET lease_until = now() WHERE state='running'"))

    owners = {job.job_id: job.owner_id for job in batch}

    class Queue:
        sent = 0

        async def create_task(self, request: CreateTask, *, seconds: float) -> Receipt:
            self.sent += 1
            if self.sent == 1:
                job_id = Task.model_validate_json(request.body).job_id
                assert await jobs.cancel(job_id, owners[job_id])
            return Receipt(name=request.name, outcome="created")

    client = Queue()
    assert await sweep_once(jobs, QUEUE, client) == 9
    assert client.sent == 10
    assert await sweep_once(jobs, QUEUE, client) == 1
    assert await sweep_once(jobs, QUEUE, client) == 0
