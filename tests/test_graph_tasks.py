import asyncio
import base64
import json
import uuid

import httpx
import pytest

from services.graph.dispatch import CreateTask, GraphQueue
from services.graph.postgres import Dispatch
from services.graph.tasks import API, LIMIT, CloudTasks, TaskError

QUEUE = GraphQueue(project_id="ok-test-project", project_number="123456", region="europe-west1")
PARENT = "projects/ok-test-project/locations/europe-west1/queues/ok-graph"
JOB = uuid.UUID("12345678-1234-4234-8234-123456789abc")
NAME = f"{PARENT}/tasks/graph-{JOB.hex}-1"


class Token:
    def __init__(self, value: str = "ya29.test-token") -> None:
        self.value = value

    async def bearer(self, *, seconds: float) -> str:
        return self.value


def request() -> CreateTask:
    return QUEUE.request(
        Dispatch(
            job_id=JOB, generation=1, reservation_id=uuid.uuid4(), destination=QUEUE.destination
        )
    )


def test_cannot_retarget_a_reservation() -> None:
    original = Dispatch(
        job_id=JOB, generation=1, reservation_id=uuid.uuid4(), destination=QUEUE.destination
    )
    moved = QUEUE.model_copy(update={"project_number": "999999"})
    with pytest.raises(ValueError, match="another queue"):
        moved.request(original)


def error(status: int, code: str) -> httpx.Response:
    return httpx.Response(status, json={"error": {"code": status, "status": code, "message": "x"}})


def streamed(response: httpx.Response) -> httpx.Response:
    """Like a network transport, leave the body unread."""
    return httpx.Response(response.status_code, stream=httpx.ByteStream(response.content))


def client(responses: list[httpx.Response], seen: list[httpx.Request]) -> CloudTasks:
    async def handle(sent: httpx.Request) -> httpx.Response:
        seen.append(sent)
        return streamed(responses.pop(0))

    return CloudTasks(Token(), transport=httpx.MockTransport(handle))


async def test_create_sends_the_exact_task() -> None:
    seen: list[httpx.Request] = []
    receipt = await client([httpx.Response(200, json={"name": NAME})], seen).create_task(
        request(), seconds=1
    )
    assert (receipt.name, receipt.outcome) == (NAME, "created")
    [sent] = seen
    assert (sent.method, str(sent.url)) == ("POST", f"{API}{PARENT}/tasks")
    assert sent.headers["authorization"] == "Bearer ya29.test-token"
    # No task-level OIDC token: the queue owns identity and audience.
    assert json.loads(sent.content) == {
        "task": {
            "name": NAME,
            "dispatchDeadline": "1500s",
            "httpRequest": {
                "url": "https://ok-graph-123456.europe-west1.run.app/v1/tasks/graph",
                "httpMethod": "POST",
                "headers": {"Content-Type": "application/json"},
                "body": base64.b64encode(f'{{"job_id":"{JOB}"}}'.encode()).decode(),
            },
        }
    }


async def test_only_already_exists_is_acknowledged() -> None:
    seen: list[httpx.Request] = []
    tasks = client([error(409, "ALREADY_EXISTS"), error(409, "ABORTED")], seen)
    assert (await tasks.create_task(request(), seconds=1)).outcome == "already_exists"
    with pytest.raises(TaskError) as raised:
        await tasks.create_task(request(), seconds=1)
    assert (raised.value.status, raised.value.code) == (409, "ABORTED")


@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(200, json={"name": f"{PARENT}/tasks/graph-{JOB.hex}-2"}),
        httpx.Response(200, content=b"not json"),
        error(403, "PERMISSION_DENIED"),
        error(404, "NOT_FOUND"),
        httpx.Response(200, json={"name": NAME, "pad": "x" * LIMIT}),
    ],
)
async def test_other_create_outcomes_raise(response: httpx.Response) -> None:
    with pytest.raises(TaskError):
        await client([response], []).create_task(request(), seconds=1)


@pytest.mark.parametrize(
    "change",
    [
        {"parent": PARENT.replace("ok-graph", "ok-other")},
        {"name": NAME.replace("-1", "-0")},
        {"url": "https://example.com/v1/tasks/graph"},
    ],
)
async def test_create_rejects_foreign_resources(change: dict[str, str]) -> None:
    seen: list[httpx.Request] = []
    with pytest.raises(ValueError, match="unexpected graph task"):
        await client([], seen).create_task(request().model_copy(update=change), seconds=1)
    assert seen == []


async def test_present_and_confirmed_missing() -> None:
    seen: list[httpx.Request] = []
    tasks = client(
        [
            httpx.Response(200, json={"name": NAME}),
            error(404, "NOT_FOUND"),
            httpx.Response(200, json={"name": PARENT, "state": "PAUSED"}),
        ],
        seen,
    )
    assert await tasks.presence(NAME, seconds=1) == "present"
    assert await tasks.presence(NAME, seconds=1) == "missing"
    assert [(r.method, str(r.url)) for r in seen] == [
        ("GET", f"{API}{NAME}?responseView=BASIC"),
        ("GET", f"{API}{NAME}?responseView=BASIC"),
        ("GET", f"{API}{PARENT}"),
    ]


@pytest.mark.parametrize(
    "responses",
    [
        [error(403, "PERMISSION_DENIED")],
        [error(429, "RESOURCE_EXHAUSTED")],
        [error(404, "PERMISSION_DENIED"), httpx.Response(200, json={"name": PARENT})],
        [httpx.Response(404, content=b"<html>"), httpx.Response(200, json={"name": PARENT})],
        [httpx.Response(200, json={"name": PARENT})],
        [error(404, "NOT_FOUND"), error(404, "NOT_FOUND")],
        [error(404, "NOT_FOUND"), error(403, "PERMISSION_DENIED")],
        [error(404, "NOT_FOUND"), httpx.Response(200, json={"name": PARENT + "x"})],
        [error(404, "NOT_FOUND"), httpx.Response(200, json={"name": PARENT, "pad": "x" * LIMIT})],
    ],
)
async def test_anything_short_of_confirmed_absence_is_unknown(
    responses: list[httpx.Response],
) -> None:
    assert await client(responses, []).presence(NAME, seconds=1) == "unknown"


async def test_lookup_refuses_foreign_names_and_tokens() -> None:
    seen: list[httpx.Request] = []
    assert await client([], seen).presence(PARENT + "/tasks/other", seconds=1) == "unknown"
    bad = client([], seen)
    bad._token = Token("ya29.x\r\nHost: evil")  # pyright: ignore[reportPrivateUsage]
    assert await bad.presence(NAME, seconds=1) == "unknown"
    with pytest.raises(TaskError, match="invalid_token"):
        await bad.create_task(request(), seconds=1)
    assert seen == []


class Leaky:
    async def bearer(self, *, seconds: float) -> str:
        raise RuntimeError("refresh failed: ya29.secret")


async def test_create_failures_carry_no_credentials() -> None:
    async def fail(sent: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("down", request=sent)

    for tasks in (
        CloudTasks(Leaky(), transport=httpx.MockTransport(fail)),
        CloudTasks(Token(), transport=httpx.MockTransport(fail)),
    ):
        with pytest.raises(TaskError) as raised:
            await tasks.create_task(request(), seconds=1)
        error = raised.value
        assert (error.code, error.__cause__, error.__context__) == ("request_failed", None, None)
        assert "ya29" not in str(error)


def hanging(after: list[httpx.Response]) -> CloudTasks:
    async def handle(sent: httpx.Request) -> httpx.Response:
        if after:
            return streamed(after.pop(0))
        await asyncio.sleep(2)
        raise AssertionError("deadline ignored")

    return CloudTasks(Token(), transport=httpx.MockTransport(handle))


async def test_deadlines_cover_every_call() -> None:
    loop = asyncio.get_running_loop()
    start = loop.time()
    assert await hanging([]).presence(NAME, seconds=0.05) == "unknown"
    assert await hanging([error(404, "NOT_FOUND")]).presence(NAME, seconds=0.05) == "unknown"
    with pytest.raises(TimeoutError):
        await hanging([]).create_task(request(), seconds=0.05)
    assert loop.time() - start < 1


class Slow:
    async def bearer(self, *, seconds: float) -> str:
        await asyncio.sleep(0.06)
        return "ya29.test-token"


async def test_one_deadline_spans_token_and_both_lookups() -> None:
    async def handle(sent: httpx.Request) -> httpx.Response:
        return streamed(error(404, "NOT_FOUND") if "tasks/" in sent.url.path else queue)

    # Each call with its token fits the budget alone. Both together do not.
    queue = httpx.Response(200, json={"name": PARENT})
    tasks = CloudTasks(Slow(), transport=httpx.MockTransport(handle))
    assert await tasks.presence(NAME, seconds=0.1) == "unknown"
    assert await tasks.presence(NAME, seconds=1) == "missing"
    with pytest.raises(TimeoutError):
        await tasks.create_task(request(), seconds=0.05)


async def test_cancellation_propagates() -> None:
    for call in (
        hanging([]).presence(NAME, seconds=30),
        hanging([]).create_task(request(), seconds=30),
    ):
        task = asyncio.ensure_future(call)
        await asyncio.sleep(0.01)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
