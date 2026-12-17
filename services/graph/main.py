"""Private dispatch only. A durable job store and queue are required before rollout."""

import asyncio
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Annotated, Literal, Protocol, Self

from fastapi import FastAPI, Request, Response
from pydantic import UUID4, BaseModel, Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from services.graph.main_path import Digest, GraphInput, MainPath
from services.http import Origin, Problem, api, read_json
from services.service_auth import GOOGLE_KEYS, require_google_caller
from services.signing import SigningKeys

DEADLINE = 10.0
# Isolated mode ignores PYTHON* variables, the user site and the working directory.
# -B restores the image's PYTHONDONTWRITEBYTECODE.
CHILD = (
    sys.executable,
    "-I",
    "-B",
    "-c",
    "import sys; sys.path.insert(0, sys.argv[1]); "
    "from services.graph.main_path import serve; serve()",
    str(Path(__file__).resolve().parents[2]),
)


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


async def compute_in_child(graph: GraphInput) -> MainPath:
    """Kill timed-out work and reap it before releasing the only worker slot."""
    data = graph.model_dump_json().encode()
    # Own the child before the first await. On cancellation kill it before joining
    # the pipe reader, then close the pipes even if the executor never started.
    with (
        subprocess.Popen(  # noqa: ASYNC220
            CHILD,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            env={},
        ) as process,
        ThreadPoolExecutor(max_workers=1) as reader,
    ):
        try:
            loop = asyncio.get_running_loop()
            output, _ = await loop.run_in_executor(reader, process.communicate, data)
        except BaseException:
            process.kill()
            raise
    if process.returncode != 0:
        raise RuntimeError(f"graph computation exited with {process.returncode}")
    return MainPath.model_validate_json(output)


async def _run(repository: Repository, job_id: UUID4) -> None:
    attempt = await repository.claim(job_id)
    if attempt == "unknown":
        raise Problem(404, "not_found")
    if attempt == "busy":
        raise Problem(503, "job_busy")
    if attempt == "terminal":
        return
    if attempt.graph.fingerprint() != attempt.input_sha256:
        raise Problem(503, "input_mismatch")
    result = await compute_in_child(attempt.graph)
    if not await repository.publish(job_id, attempt.attempt_id, result):
        raise Problem(503, "lease_lost")


def create_app(*, repository: Repository | None = None) -> FastAPI:
    app = api("ok-graph")
    config = Settings()
    keys = SigningKeys(GOOGLE_KEYS)
    slot = asyncio.Lock()

    @app.post("/v1/tasks/graph", status_code=204)
    async def dispatch(request: Request) -> Response:
        await require_google_caller(
            request, keys, config.ok_graph_audience, config.ok_graph_caller_ids
        )
        if repository is None:
            raise Problem(503, "graph_unavailable")
        if slot.locked():
            raise Problem(429, "rate_limited")
        try:
            async with asyncio.timeout(DEADLINE), slot:
                if request.query_params:
                    raise Problem(400, "invalid_parameter")
                task = await read_json(request, Task, limit=128)
                await _run(repository, task.job_id)
        except TimeoutError:
            raise Problem(504, "upstream_timeout") from None
        return Response(status_code=204)

    return app
