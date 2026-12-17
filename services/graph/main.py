"""Private dispatch only. A durable job store and queue are required before rollout."""

import asyncio
from collections.abc import Awaitable, Callable
from typing import Annotated, Literal, Protocol, Self

from fastapi import FastAPI, Request, Response
from pydantic import UUID4, BaseModel, Field, ValidationError, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from services.graph.main_path import Digest, GraphInput, MainPath, main_path
from services.http import Origin, Problem, api
from services.service_auth import GOOGLE_KEYS, require_google_caller
from services.signing import SigningKeys

DEADLINE = 10.0


class Settings(BaseSettings):
    model_config = SettingsConfigDict(hide_input_in_errors=True)
    ok_graph_audience: Origin | None = None
    ok_graph_caller_ids: frozenset[Annotated[str, Field(pattern=r"^[0-9]{1,32}$")]] = frozenset()

    @model_validator(mode="after")
    def check_identity(self) -> Self:
        audience = self.ok_graph_audience
        if audience is None and not self.ok_graph_caller_ids:
            return self  # Unconfigured workers deny all callers.
        if (
            not audience
            or audience.scheme != "https"
            or audience.port != 443
            or not (audience.host or "").endswith(".run.app")
            or not self.ok_graph_caller_ids
        ):
            raise ValueError("set OK_GRAPH_AUDIENCE to the run.app origin and OK_GRAPH_CALLER_IDS")
        return self


class Task(BaseModel, extra="forbid", strict=True):
    job_id: UUID4


class Attempt(BaseModel, extra="forbid", strict=True, frozen=True):
    attempt_id: UUID4
    input_sha256: Digest
    graph: GraphInput


class Repository(Protocol):
    async def claim(self, job_id: UUID4) -> Attempt | Literal["unknown", "busy", "terminal"]:
        """Atomically lease queued or abandoned work with a fresh ID and a bounded retry count.

        Return the hash frozen at submission and the corresponding verified manifest's graph.
        Completed, failed, cancelled and expired jobs are terminal.
        """
        ...

    async def publish(self, job_id: UUID4, attempt_id: UUID4, result: MainPath) -> bool:
        """Commit result and success atomically only for the current, live, uncancelled lease."""
        ...


async def _task(request: Request) -> Task:
    if (
        request.query_params
        or request.headers.get("content-type", "").split(";")[0] != "application/json"
    ):
        raise Problem(400, "invalid_parameter")
    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > 128:
            raise Problem(413, "payload_too_large")
        body.extend(chunk)
    try:
        return Task.model_validate_json(body)
    except ValidationError:
        raise Problem(400, "invalid_parameter") from None


async def _run(
    repository: Repository, job_id: UUID4, compute: Callable[[GraphInput], Awaitable[MainPath]]
) -> None:
    attempt = await repository.claim(job_id)
    if attempt == "unknown":
        raise Problem(404, "not_found")
    if attempt == "busy":
        raise Problem(503, "job_busy")
    if attempt == "terminal":
        return
    if attempt.graph.fingerprint() != attempt.input_sha256:
        raise Problem(503, "input_mismatch")
    result = await compute(attempt.graph)
    if not await repository.publish(job_id, attempt.attempt_id, result):
        raise Problem(503, "lease_lost")


def create_app(*, repository: Repository | None = None) -> FastAPI:
    app = api("ok-graph")
    config = Settings()
    keys = SigningKeys(GOOGLE_KEYS)
    slot = asyncio.Lock()
    pending: set[asyncio.Task[MainPath]] = set()

    def finished(task: asyncio.Task[MainPath]) -> None:
        pending.discard(task)
        if not task.cancelled():
            task.exception()  # Retrieve late errors even if the request was cancelled.

    async def compute(graph: GraphInput) -> MainPath:
        task = asyncio.create_task(asyncio.to_thread(main_path, graph))
        pending.add(task)
        task.add_done_callback(finished)
        return await asyncio.shield(task)

    @app.post("/v1/tasks/graph", status_code=204)
    async def dispatch(request: Request) -> Response:
        await require_google_caller(
            request, keys, config.ok_graph_audience, config.ok_graph_caller_ids
        )
        if repository is None:
            raise Problem(503, "graph_unavailable")
        # A cancelled request releases the lock before its CPU thread stops.
        if slot.locked() or pending:
            raise Problem(429, "rate_limited")
        try:
            async with asyncio.timeout(DEADLINE), slot:
                task = await _task(request)
                await _run(repository, task.job_id, compute)
        except TimeoutError:
            raise Problem(504, "upstream_timeout") from None
        return Response(status_code=204)

    return app
