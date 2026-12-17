"""Local PostgreSQL adapter for bounded graph tasks. No default connection or queue."""

from typing import Literal
from uuid import uuid4

from pydantic import UUID4, AwareDatetime, BaseModel, PositiveInt
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine

from services.graph.main import Attempt, Task
from services.graph.main_path import GraphInput, MainPath


class Job(BaseModel, strict=True, frozen=True, extra="forbid"):
    job_id: UUID4
    owner_id: UUID4
    expires_at: AwareDatetime
    graph: GraphInput


class Dispatch(BaseModel, strict=True, frozen=True, extra="forbid"):
    job_id: UUID4
    generation: PositiveInt
    reservation_id: UUID4
    destination: str

    @property
    def task_name(self) -> str:
        return f"graph-{self.job_id.hex}-{self.generation}"

    @property
    def body(self) -> bytes:
        return Task(job_id=self.job_id).model_dump_json().encode()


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

    async def reserve_dispatch(
        self, destination: str, *, for_lookup: bool = False
    ) -> Dispatch | None:
        """Reserve a pending enqueue or rotate one overdue acknowledgement behind its peers.

        The first reservation binds the job to `destination`. Jobs bound elsewhere are skipped.
        """
        reservation_id = uuid4()
        async with self._engine.begin() as connection:
            pending = await connection.execute(
                text("""
                    WITH due AS (
                        SELECT job_id FROM graph.jobs
                        WHERE state = 'queued' AND dispatch_acked = :acked AND attempts < 3
                          AND (destination IS NULL OR destination = :destination)
                          AND dispatch_due <= statement_timestamp()
                          AND expires_at > statement_timestamp()
                        ORDER BY dispatch_due, job_id LIMIT 1 FOR UPDATE SKIP LOCKED
                    )
                    UPDATE graph.jobs AS j
                    SET reservation_id = :reservation, destination = :destination,
                        dispatch_due = statement_timestamp() + interval '30s'
                    FROM due WHERE j.job_id = due.job_id
                    RETURNING j.job_id, j.dispatch_generation, j.destination
                """),
                {"reservation": reservation_id, "acked": for_lookup, "destination": destination},
            )
            row = pending.one_or_none()
            if row is None:
                return None
            return Dispatch(
                job_id=row.job_id,
                generation=row.dispatch_generation,
                reservation_id=reservation_id,
                destination=row.destination,
            )

    async def acknowledge(self, dispatch: Dispatch) -> bool:
        """Accept only the live reservation. Allow five minutes for the task to start."""
        async with self._engine.begin() as connection:
            if await _lock(connection, dispatch.job_id) != "queued":
                return False
            accepted = await connection.execute(
                text("""
                    UPDATE graph.jobs SET dispatch_acked = true, reservation_id = NULL,
                                          dispatch_due = statement_timestamp() + interval '5 min'
                    WHERE job_id = :job_id AND dispatch_generation = :generation
                      AND destination = :destination
                      AND NOT dispatch_acked AND reservation_id = :reservation_id
                      AND dispatch_due > statement_timestamp()
                      AND expires_at > statement_timestamp()
                    RETURNING job_id
                """),
                dispatch.model_dump(),
            )
            return accepted.first() is not None

    async def reconcile(self, *, missing: Dispatch | None = None) -> int:
        """Recover up to 100 due jobs. Only pass a dispatch confirmed absent from the queue."""
        async with self._engine.begin() as connection:
            updated = await connection.execute(
                text("""
                    WITH due AS (
                        SELECT job_id,
                            CASE WHEN expires_at <= statement_timestamp() THEN 'expired'
                                 WHEN attempts >= 3 OR dispatch_generation >= 3 THEN 'failed'
                                 ELSE 'queued' END AS next_state
                        FROM graph.jobs
                        WHERE state IN ('queued', 'running')
                          AND (expires_at <= statement_timestamp()
                            OR (state = 'running' AND lease_until <= statement_timestamp())
                            OR (state = 'queued' AND dispatch_acked AND job_id = :missing_id
                                AND dispatch_generation = :missing_generation
                                AND destination = :missing_destination
                                AND reservation_id = :missing_reservation
                                AND dispatch_due > statement_timestamp()))
                        ORDER BY expires_at, job_id LIMIT 100 FOR UPDATE SKIP LOCKED
                    )
                    UPDATE graph.jobs AS j
                    SET state = due.next_state, attempt_id = NULL, lease_until = NULL,
                        dispatch_generation = dispatch_generation
                            + CASE WHEN due.next_state = 'queued' THEN 1 ELSE 0 END,
                        dispatch_due = statement_timestamp(), dispatch_acked = false,
                        reservation_id = NULL
                    FROM due WHERE j.job_id = due.job_id
                    RETURNING j.job_id
                """),
                {
                    "missing_id": missing.job_id if missing else None,
                    "missing_destination": missing.destination if missing else None,
                    "missing_generation": missing.generation if missing else None,
                    "missing_reservation": missing.reservation_id if missing else None,
                },
            )
            return len(updated.all())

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
