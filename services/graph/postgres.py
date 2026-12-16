"""Local PostgreSQL adapter for bounded graph tasks. No default connection or dispatch."""

from typing import Literal
from uuid import uuid4

from pydantic import UUID4, AwareDatetime, BaseModel
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine

from services.graph.main import Attempt
from services.graph.main_path import GraphInput, MainPath


class Job(BaseModel, strict=True, frozen=True, extra="forbid"):
    job_id: UUID4
    owner_id: UUID4
    expires_at: AwareDatetime
    graph: GraphInput


async def _lock(connection: AsyncConnection, job_id: UUID4) -> str | None:
    # Check deadlines in a subsequent statement. A transaction may wait past expiry here.
    return await connection.scalar(
        text("SELECT state FROM graph.jobs WHERE job_id = :id FOR UPDATE"), {"id": job_id}
    )


class PostgresRepository:
    def __init__(self, engine: AsyncEngine) -> None:
        self._engine = engine

    async def insert(self, job: Job) -> None:
        """Freeze verified inputs once. Duplicate IDs cannot replace an existing job."""
        async with self._engine.begin() as connection:
            await connection.execute(
                text("""
                    INSERT INTO graph.jobs (job_id, owner_id, expires_at, input_json, input_sha256)
                    VALUES (:id, :owner, :expires, :graph, :digest)
                """),
                dict(
                    id=job.job_id,
                    owner=job.owner_id,
                    expires=job.expires_at,
                    graph=job.graph.model_dump_json(),
                    digest=job.graph.fingerprint(),
                ),
            )

    async def claim(self, job_id: UUID4) -> Attempt | Literal["unknown", "busy", "terminal"]:
        async with self._engine.begin() as connection:
            state = await _lock(connection, job_id)
            if state is None:
                return "unknown"
            if state not in ("queued", "running"):
                return "terminal"
            attempt_id = uuid4()
            claimed = await connection.execute(
                text("""
                    UPDATE graph.jobs
                    SET state = 'running', attempts = attempts + 1, attempt_id = :attempt,
                        lease_until = least(expires_at, statement_timestamp() + interval '30s')
                    WHERE job_id = :id AND expires_at > statement_timestamp() AND attempts < 3
                      AND (state = 'queued' OR
                           (state = 'running' AND lease_until <= statement_timestamp()))
                    RETURNING input_json, input_sha256
                """),
                {"id": job_id, "attempt": attempt_id},
            )
            row = claimed.one_or_none()
            if row is None:
                # A live third attempt can still finish. Only fail it once its lease lapses.
                closed = await connection.execute(
                    text("""
                        UPDATE graph.jobs
                        SET state = CASE WHEN expires_at <= statement_timestamp()
                                         THEN 'expired' ELSE 'failed' END,
                            attempt_id = NULL, lease_until = NULL
                        WHERE job_id = :id
                          AND (expires_at <= statement_timestamp() OR
                               (attempts >= 3 AND lease_until <= statement_timestamp()))
                        RETURNING job_id
                    """),
                    {"id": job_id},
                )
                return "terminal" if closed.first() else "busy"

        # Decode after commit so a malformed snapshot cannot roll back the attempt budget.
        return Attempt(
            attempt_id=attempt_id,
            input_sha256=row.input_sha256,
            graph=GraphInput.model_validate_json(row.input_json),
        )

    async def publish(self, job_id: UUID4, attempt_id: UUID4, result: MainPath) -> bool:
        async with self._engine.begin() as connection:
            if await _lock(connection, job_id) != "running":
                return False
            saved = await connection.execute(
                text("""
                    UPDATE graph.jobs SET state = 'succeeded', result_json = :result,
                                          attempt_id = NULL, lease_until = NULL
                    WHERE job_id = :id AND state = 'running' AND attempt_id = :attempt
                      AND lease_until > statement_timestamp() AND expires_at > statement_timestamp()
                    RETURNING job_id
                """),
                {"id": job_id, "attempt": attempt_id, "result": result.model_dump_json()},
            )
            return saved.first() is not None

    async def cancel(self, job_id: UUID4, owner_id: UUID4) -> bool:
        async with self._engine.begin() as connection:
            if await _lock(connection, job_id) not in ("queued", "running"):
                return False
            cancelled = await connection.execute(
                text("""
                    UPDATE graph.jobs SET state = 'cancelled', attempt_id = NULL, lease_until = NULL
                    WHERE job_id = :id AND owner_id = :owner AND state IN ('queued', 'running')
                      AND expires_at > statement_timestamp()
                    RETURNING job_id
                """),
                {"id": job_id, "owner": owner_id},
            )
            return cancelled.first() is not None
