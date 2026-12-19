"""One explicitly invoked graph sweep. The queue owns the OIDC identity and audience."""

import asyncio
from typing import Literal, Protocol

from pydantic import BaseModel, Field

from services.graph.postgres import Dispatch, PostgresRepository

CREATE_TIMEOUT = 5.0
LOOKUP_TIMEOUT = 2.0


class CreateTask(BaseModel, strict=True, frozen=True, extra="forbid"):
    parent: str
    name: str
    url: str
    body: bytes
    http_method: Literal["POST"] = "POST"
    content_type: Literal["application/json"] = "application/json"
    dispatch_deadline_seconds: Literal[1500] = 1500


class GraphQueue(BaseModel, strict=True, frozen=True, extra="forbid"):
    project_id: str = Field(pattern=r"^[a-z][a-z0-9-]{4,28}[a-z0-9]$")
    project_number: str = Field(pattern=r"^[1-9][0-9]{0,19}$")
    region: str = Field(pattern=r"^[a-z]+-[a-z]+[0-9]+$")

    @property
    def destination(self) -> str:
        return f"{self.project_id}/{self.project_number}/{self.region}/ok-graph"

    def request(self, dispatch: Dispatch) -> CreateTask:
        if dispatch.destination != self.destination:
            raise ValueError("graph dispatch belongs to another queue")
        parent = f"projects/{self.project_id}/locations/{self.region}/queues/ok-graph"
        host = f"ok-graph-{self.project_number}.{self.region}.run.app"
        return CreateTask(
            parent=parent,
            name=f"{parent}/tasks/{dispatch.task_name}",
            url=f"https://{host}/v1/tasks/graph",
            body=dispatch.body,
        )


class Receipt(BaseModel, strict=True, frozen=True, extra="forbid"):
    name: str
    outcome: Literal["created", "already_exists"]


class TaskError(Exception):
    """A rejected call. Carries the HTTP status and Google status code, never the body."""

    def __init__(self, status: int, code: str) -> None:
        super().__init__(f"cloud tasks {status} {code}")
        self.status = status
        self.code = code


class QueueClient(Protocol):
    async def create_task(self, request: CreateTask, *, seconds: float) -> Receipt:
        """One attempt. Only translate ALREADY_EXISTS for the requested task. Raise otherwise."""
        ...


class TaskLookup(Protocol):
    async def presence(
        self, name: str, *, seconds: float
    ) -> Literal["present", "missing", "unknown"]:
        """Only report missing for confirmed absence of this exact task. Denials are unknown."""
        ...


async def _missing(
    jobs: PostgresRepository, queue: GraphQueue, lookup: TaskLookup
) -> Dispatch | None:
    check = await jobs.reserve_dispatch(queue.destination, for_lookup=True)
    if check is None:
        return None
    try:
        async with asyncio.timeout(LOOKUP_TIMEOUT):
            status = await lookup.presence(queue.request(check).name, seconds=LOOKUP_TIMEOUT)
    except OSError:
        return None
    return check if status == "missing" else None


async def sweep_once(
    jobs: PostgresRepository,
    queue: GraphQueue,
    client: QueueClient,
    *,
    lookup: TaskLookup | None = None,
) -> int:
    """Return the number of live acknowledgements. Failures leave reservations to expire.

    Continue past transient create failures, up to three in a row. Surface the first
    after the sweep. Stop immediately on configuration errors or unexpected replies.
    """
    acknowledged, failed = 0, 0
    failure: Exception | None = None
    try:
        # Stay inside the 30s reservation. A backlog alone never proves a task is missing.
        async with asyncio.timeout(20):
            await jobs.reconcile()
            for _ in range(10):
                dispatch = await jobs.reserve_dispatch(queue.destination)
                if dispatch is None:
                    break
                request = queue.request(dispatch)
                try:
                    async with asyncio.timeout(CREATE_TIMEOUT):
                        receipt = await client.create_task(request, seconds=CREATE_TIMEOUT)
                except (TimeoutError, TaskError) as error:
                    if isinstance(error, TaskError) and error.status not in (500, 502, 503, 504):
                        raise
                    # The reservation moves this job behind its peers. A later sweep resends it.
                    failure = failure or error
                    failed += 1
                    if failed == 3:
                        break
                    continue
                if receipt.name != request.name:
                    raise ValueError("unexpected graph task receipt")
                failed = 0
                if await jobs.acknowledge(dispatch):
                    acknowledged += 1
            # Optional and last, so a failing lookup cannot hold back pending sends.
            # The replacement is sent by the next sweep.
            if lookup is not None and (missing := await _missing(jobs, queue, lookup)):
                await jobs.reconcile(missing=missing)
    except Exception as error:
        if failure is None:
            raise
        raise error from failure
    if failure is not None:
        raise failure
    return acknowledged
