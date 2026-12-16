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

from services.graph.main import Attempt, Repository
from services.graph.main_path import MainPath, main_path
from services.graph.postgres import Job, PostgresRepository
from tests.test_graph import graph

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
