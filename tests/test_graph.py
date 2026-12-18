"""Offline worker integration with a disposable issuer key and explicit job-store double."""

import asyncio
import json
import os
import signal
import subprocess
import sys
import time
from typing import Any, Literal
from uuid import UUID, uuid4

import httpx
import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa
from jwt.algorithms import RSAAlgorithm
from pydantic import ValidationError

from services import signing
from services.graph import main as worker
from services.graph.main import Attempt, create_app
from services.graph.main_path import MAX_PAPERS, Citation, GraphInput, MainPath, Version, main_path

VERSION = Version(
    release="2026-12-01", manifest_sha256="a" * 64, layer="raw", algorithm="spc-forward-v1"
)
AUDIENCE = "https://graph.run.app"
ROUTE = "/v1/tasks/graph"


def graph(*flow: tuple[int, int]) -> GraphInput:
    return GraphInput(
        version=VERSION,
        seeds=("1",),
        citations=tuple(
            Citation(citation_id=i, cited=str(u), citing=str(v)) for i, (u, v) in enumerate(flow, 1)
        ),
    )


def test_forward_spc_keeps_ties_and_original_citations_through_cycles() -> None:
    # 1 -> {2,3} -> 4 -> {5 or 6} beats both the shortcut and a separate single path.
    data = graph((1, 2), (1, 3), (2, 3), (3, 2), (3, 4), (4, 5), (4, 6), (2, 7), (8, 9), (2, 2))
    result = main_path(data)
    assert result.total_paths == "4"
    assert result.components == (("1",), ("2", "3"), ("4",), ("5",), ("6",))
    assert result.citations == data.citations[:7]
    shuffled = GraphInput(version=VERSION, seeds=data.seeds, citations=data.citations[::-1])
    assert main_path(shuffled) == result
    assert main_path(graph()).components == ()
    assert main_path(graph((1, 2), (2, 1))).total_paths == "0"


def test_deep_graph_and_bounds() -> None:
    chain = tuple((i, i + 1) for i in range(1, MAX_PAPERS))
    assert len(main_path(graph(*chain)).components) == MAX_PAPERS
    with pytest.raises(ValidationError, match="too many papers"):
        graph(*chain, (MAX_PAPERS, 0))
    with pytest.raises(ValidationError):
        Version.model_validate({**VERSION.model_dump(), "layer": "work"})


class Jobs:
    def __init__(self) -> None:
        data = graph((1, 2))
        self.job_id = uuid4()
        self.attempt = Attempt(attempt_id=uuid4(), graph=data, input_sha256=data.fingerprint())
        self.claims = 0
        self.result: MainPath | None = None
        self.live_attempt = self.attempt.attempt_id

    async def claim(self, job_id: UUID) -> Attempt | Literal["unknown", "terminal"]:
        self.claims += 1
        if job_id != self.job_id:
            return "unknown"
        return "terminal" if self.result else self.attempt

    async def publish(self, job_id: UUID, attempt_id: UUID, result: MainPath) -> bool:
        assert job_id == self.job_id and attempt_id == self.attempt.attempt_id
        assert self.result is None
        if self.live_attempt != attempt_id:
            return False
        self.result = result
        return True


@pytest.fixture
def identity(monkeypatch: pytest.MonkeyPatch) -> dict[str, str]:
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    now = int(time.time())

    async def jwks(request: httpx.Request, *, seconds: int) -> bytes:
        assert str(request.url) == "https://www.googleapis.com/oauth2/v3/certs"
        public = RSAAlgorithm.to_jwk(key.public_key(), as_dict=True)
        return json.dumps({"keys": [{**public, "kid": "k"}]}).encode()

    def sign(audience: str, subject: str) -> str:
        token = jwt.encode(
            dict(
                iss="https://accounts.google.com",
                aud=audience,
                sub=subject,
                azp=subject,
                iat=now - 1,
                exp=now + 60,
            ),
            key,
            algorithm="RS256",
            headers={"kid": "k"},
        )
        return f"Bearer {token}"

    monkeypatch.setattr(signing, "fetch", jwks)
    monkeypatch.setenv("OK_GRAPH_AUDIENCE", AUDIENCE)
    monkeypatch.setenv("OK_GRAPH_CALLER_IDS", '["123"]')
    return {
        "task": sign(AUDIENCE, "123"),
        "app": sign(AUDIENCE, "456"),
        "search": sign("https://search.run.app", "123"),
    }


async def test_private_dispatch(identity: dict[str, str], monkeypatch: pytest.MonkeyPatch) -> None:
    jobs = Jobs()
    payload = {"job_id": str(jobs.job_id)}
    headers = {"Authorization": identity["task"]}
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(create_app()), base_url=AUDIENCE
    ) as client:
        assert (await client.post(ROUTE, json=payload, headers=headers)).status_code == 503

    monkeypatch.delenv("OK_GRAPH_CALLER_IDS")
    monkeypatch.delenv("OK_GRAPH_AUDIENCE")
    monkeypatch.setenv("OK_SEARCH_AUDIENCE", AUDIENCE)
    monkeypatch.setenv("OK_SEARCH_CALLER_IDS", '["123"]')
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(create_app(repository=jobs)), base_url=AUDIENCE
    ) as client:
        assert (await client.post(ROUTE, json=payload, headers=headers)).status_code == 403
    assert jobs.claims == 0


async def test_replay_and_fencing(identity: dict[str, str]) -> None:
    jobs = Jobs()
    payload = {"job_id": str(jobs.job_id)}
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(create_app(repository=jobs)), base_url=AUDIENCE
    ) as client:
        for headers in (
            {},
            {"Authorization": identity["app"]},
            {"Authorization": identity["search"]},
        ):
            assert (await client.post(ROUTE, json=payload, headers=headers)).status_code == 403
        client.headers["Authorization"] = identity["task"]
        assert (await client.post(ROUTE, json={**payload, "seeds": []})).status_code == 400
        assert (await client.post(ROUTE, json={"job_id": "x" * 150})).status_code == 413
        assert jobs.claims == 0
        assert (await client.post(ROUTE, json={"job_id": str(uuid4())})).status_code == 404
        original = jobs.attempt
        jobs.attempt = Attempt(
            attempt_id=uuid4(), graph=graph(), input_sha256=original.input_sha256
        )
        assert (await client.post(ROUTE, json=payload)).status_code == 503
        assert jobs.result is None
        # A replacement worker has taken the lease by the time this attempt finishes.
        jobs.attempt = Attempt(
            attempt_id=uuid4(), graph=original.graph, input_sha256=original.input_sha256
        )
        stale = await client.post(ROUTE, json=payload)
        assert stale.status_code == 503 and stale.json()["code"] == "lease_lost"
        assert jobs.result is None
        jobs.attempt = original
        for _ in range(2):
            response = await client.post(ROUTE, json=payload)
            assert response.status_code == 204 and not response.content
        assert jobs.result == main_path(original.graph)


SPIN = "import time\nend = time.time() + 20\nwhile time.time() < end: pass"


def spawned(monkeypatch: pytest.MonkeyPatch, *, busy: int = 0) -> list[subprocess.Popen[bytes]]:
    """Record started processes. The first `busy` ones spin for up to 20 seconds instead."""
    started: list[subprocess.Popen[bytes]] = []

    class Spawn(subprocess.Popen[bytes]):
        def __init__(self, args: Any, *rest: Any, **kwargs: Any) -> None:  # noqa: ANN401
            if len(started) < busy:
                args = (sys.executable, "-I", "-c", SPIN)
            super().__init__(args, *rest, **kwargs)
            started.append(self)

    monkeypatch.setattr(subprocess, "Popen", Spawn)
    return started


def reaped(process: subprocess.Popen[bytes]) -> bool:
    try:
        os.kill(process.pid, 0)  # A zombie still answers.
    except ProcessLookupError:
        return process.returncode == -signal.SIGKILL
    return False


async def test_timeout_kills_the_computation_and_frees_the_slot(
    identity: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    started = spawned(monkeypatch, busy=1)
    first, second = Jobs(), Jobs()
    jobs = {job.job_id: job for job in (first, second)}

    class Store:
        async def claim(self, job_id: UUID) -> Attempt | Literal["unknown", "terminal"]:
            return await jobs[job_id].claim(job_id)

        async def publish(self, job_id: UUID, attempt_id: UUID, result: MainPath) -> bool:
            return await jobs[job_id].publish(job_id, attempt_id, result)

    monkeypatch.setattr(worker, "DEADLINE", 0.5)
    async with (
        asyncio.timeout(10),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(create_app(repository=Store())),
            base_url=AUDIENCE,
            headers={"Authorization": identity["task"]},
        ) as client,
    ):
        response = await client.post(ROUTE, json={"job_id": str(first.job_id)})
        assert response.status_code == 504
        assert reaped(started[0])
        monkeypatch.setattr(worker, "DEADLINE", 10.0)
        response = await client.post(ROUTE, json={"job_id": str(second.job_id)})
        assert response.status_code == 204
    assert (first.claims, first.result) == (1, None)
    assert second.claims == 1 and second.result == main_path(second.attempt.graph)
    assert started[1].returncode == 0


async def test_cancellation_failure_and_shutdown_reap_the_process(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    started = spawned(monkeypatch, busy=4)
    async with asyncio.timeout(10):
        for pause in (0.0, 0.5):
            task = asyncio.create_task(worker.compute_in_child(graph((1, 2))))
            await asyncio.sleep(pause)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

        def refuse(*args: object) -> None:
            raise RuntimeError("executor unavailable")

        with monkeypatch.context() as patch:
            patch.setattr(asyncio.get_running_loop(), "run_in_executor", refuse)
            with pytest.raises(RuntimeError, match="executor unavailable"):
                await worker.compute_in_child(graph((1, 2)))

        async def abandon() -> None:
            asyncio.get_running_loop().create_task(worker.compute_in_child(graph((1, 2))))
            await asyncio.sleep(0.5)

        # Loop shutdown cancels the computation too.
        await asyncio.to_thread(asyncio.run, abandon())
    assert len(started) == 4 and all(map(reaped, started))
    for process in started:
        assert process.stdin is not None and process.stdin.closed
        assert process.stdout is not None and process.stdout.closed
